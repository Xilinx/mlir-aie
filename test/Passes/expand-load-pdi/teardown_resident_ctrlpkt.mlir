// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt --aie-expand-load-pdi='ctrl-pkt=true teardown=true' %s | FileCheck %s

// Under control-packet teardown, a teardown of the resident configuration goes
// as control packets of the device's teardown, as a configuration's own
// teardown does (the overlay's routes stay), then a barrier.

// CHECK-LABEL: aie.runtime_sequence @teardown
// CHECK-NOT: aiex.npu.write_teardown
// CHECK: aiex.set_device @a
// CHECK: aiex.control_packet_barrier
// CHECK-NOT: aiex.npu.write_teardown
// CHECK: {{^    }}}

module {
  aie.device(npu2_1col) @transport_a {} {aie.is_ctrl_pkt_overlay}
  aie.device(npu2_1col) @a {
    %t = aie.tile(0, 2)
    %c = aie.core(%t) {
      aie.end
    }
  } {overlay = @transport_a}
  aie.device(npu2_1col) @main {
    aie.runtime_sequence @teardown() {
      aiex.npu.write_teardown @a {resident}
    }
  }
}
