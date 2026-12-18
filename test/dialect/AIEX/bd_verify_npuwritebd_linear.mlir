//===- bd_verify_npuwritebd_linear.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An npu.writebd is linear, and its d0_size exempt from the D0 wrap range,
// only when no higher dimension is active: d1_size = 1 alone is not enough
// once d2 (and d3) wrap.

// RUN: aie-opt --verify-diagnostics --split-input-file %s

// Control: d1, d2 and d3 all inactive, so the BD is linear and a d0_size past
// the npu2 memtile's 10-bit D0 wrap is accepted.
module {
  aie.device(npu2) {
    aie.runtime_sequence() {
      aiex.npu.writebd {column = 0 : i32, row = 1 : i32, buffer_length = 1024 : i32, d0_size = 1024 : i32, d1_size = 1 : i32, d2_size = 1 : i32, d2_stride = 0 : i32, bd_id = 0 : i32, buffer_offset = 0 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32, d0_zero_before = 0 : i32, d1_stride = 0 : i32, d1_zero_after = 0 : i32, d1_zero_before = 0 : i32, d2_zero_after = 0 : i32, d2_zero_before = 0 : i32, enable_packet = 0 : i32, iteration_current = 0 : i32, iteration_size = 0 : i32, iteration_stride = 0 : i32, lock_acq_enable = 0 : i32, lock_acq_id = 0 : i32, lock_acq_val = 0 : i32, lock_rel_id = 0 : i32, lock_rel_val = 0 : i32, next_bd = 0 : i32, out_of_order_id = 0 : i32, packet_id = 0 : i32, packet_type = 0 : i32, use_next_bd = 0 : i32, valid_bd = 1 : i32}
    }
  }
}

// -----

// d1_size = 1 but d2_size = 2: d2 is active, so d0_size must fit the D0 wrap.
module {
  aie.device(npu2) {
    aie.runtime_sequence() {
      // expected-error@+1 {{D0 Size exceeds the [0:1023] range.}}
      aiex.npu.writebd {column = 0 : i32, row = 1 : i32, buffer_length = 2048 : i32, d0_size = 1024 : i32, d1_size = 1 : i32, d2_size = 2 : i32, d2_stride = 1023 : i32, bd_id = 0 : i32, buffer_offset = 0 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32, d0_zero_before = 0 : i32, d1_stride = 0 : i32, d1_zero_after = 0 : i32, d1_zero_before = 0 : i32, d2_zero_after = 0 : i32, d2_zero_before = 0 : i32, enable_packet = 0 : i32, iteration_current = 0 : i32, iteration_size = 0 : i32, iteration_stride = 0 : i32, lock_acq_enable = 0 : i32, lock_acq_id = 0 : i32, lock_acq_val = 0 : i32, lock_rel_id = 0 : i32, lock_rel_val = 0 : i32, next_bd = 0 : i32, out_of_order_id = 0 : i32, packet_id = 0 : i32, packet_type = 0 : i32, use_next_bd = 0 : i32, valid_bd = 1 : i32}
    }
  }
}

// -----

// The same with a d3 on the npu2 memtile.
module {
  aie.device(npu2) {
    aie.runtime_sequence() {
      // expected-error@+1 {{D0 Size exceeds the [0:1023] range.}}
      aiex.npu.writebd {column = 0 : i32, row = 1 : i32, buffer_length = 4096 : i32, d0_size = 1024 : i32, d1_size = 1 : i32, d2_size = 2 : i32, d2_stride = 1023 : i32, d3_size = 2 : i32, d3_stride = 2047 : i32, bd_id = 0 : i32, buffer_offset = 0 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32, d0_zero_before = 0 : i32, d1_stride = 0 : i32, d1_zero_after = 0 : i32, d1_zero_before = 0 : i32, d2_zero_after = 0 : i32, d2_zero_before = 0 : i32, enable_packet = 0 : i32, iteration_current = 0 : i32, iteration_size = 0 : i32, iteration_stride = 0 : i32, lock_acq_enable = 0 : i32, lock_acq_id = 0 : i32, lock_acq_val = 0 : i32, lock_rel_id = 0 : i32, lock_rel_val = 0 : i32, next_bd = 0 : i32, out_of_order_id = 0 : i32, packet_id = 0 : i32, packet_type = 0 : i32, use_next_bd = 0 : i32, valid_bd = 1 : i32}
    }
  }
}

// -----

// An AIE4 shim BD with d1_size = 1 and an active d2 under a d3.
module {
  aie.device(npu3) {
    aie.runtime_sequence() {
      // expected-error@+1 {{D0 Size exceeds the [0:4095] range.}}
      aiex.npu.writebd {column = 0 : i32, row = 0 : i32, channel = 0 : i32, direction = 0 : i32, buffer_length = 16384 : i32, d0_size = 4096 : i32, d1_size = 1 : i32, d2_size = 2 : i32, d2_stride = 4095 : i32, d3_size = 2 : i32, d3_stride = 8191 : i32, bd_id = 0 : i32, buffer_offset = 0 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32, d0_zero_before = 0 : i32, d1_stride = 0 : i32, d1_zero_after = 0 : i32, d1_zero_before = 0 : i32, d2_zero_after = 0 : i32, d2_zero_before = 0 : i32, enable_packet = 0 : i32, iteration_current = 0 : i32, iteration_size = 0 : i32, iteration_stride = 0 : i32, lock_acq_enable = 0 : i32, lock_acq_id = 0 : i32, lock_acq_val = 0 : i32, lock_rel_id = 0 : i32, lock_rel_val = 0 : i32, next_bd = 0 : i32, out_of_order_id = 0 : i32, packet_id = 0 : i32, packet_type = 0 : i32, use_next_bd = 0 : i32, valid_bd = 1 : i32}
    }
  }
}

// -----

// Control: a linear AIE4 shim BD with a d0_size past the 12-bit D0 wrap.
module {
  aie.device(npu3) {
    aie.runtime_sequence() {
      aiex.npu.writebd {column = 0 : i32, row = 0 : i32, channel = 0 : i32, direction = 0 : i32, buffer_length = 4096 : i32, d0_size = 4096 : i32, d1_size = 1 : i32, d2_size = 0 : i32, d2_stride = 0 : i32, bd_id = 0 : i32, buffer_offset = 0 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32, d0_zero_before = 0 : i32, d1_stride = 0 : i32, d1_zero_after = 0 : i32, d1_zero_before = 0 : i32, d2_zero_after = 0 : i32, d2_zero_before = 0 : i32, enable_packet = 0 : i32, iteration_current = 0 : i32, iteration_size = 0 : i32, iteration_stride = 0 : i32, lock_acq_enable = 0 : i32, lock_acq_id = 0 : i32, lock_acq_val = 0 : i32, lock_rel_id = 0 : i32, lock_rel_val = 0 : i32, next_bd = 0 : i32, out_of_order_id = 0 : i32, packet_id = 0 : i32, packet_type = 0 : i32, use_next_bd = 0 : i32, valid_bd = 1 : i32}
    }
  }
}
