//===- configure_keep.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-materialize-runtime-sequences --aie-expand-load-pdi="ctrl-pkt=true teardown=true" %s | FileCheck %s

// Under control-packet teardown, a configuration is torn down where it ends
// (@plain: its configuration's packets, then its teardown's: an independent
// barrier and a barrier), unless its configure has `keep`: then it stays for
// later sequences (@kept ends at the barrier after its configuration), which
// run on it (`resident`) and tear it down (`write_teardown {resident}`, the
// device's teardown packets).

// CHECK-LABEL: aie.runtime_sequence @kept
// CHECK-NEXT: aiex.npu.load_pdi {device_ref = @transport_a
// CHECK-NEXT: aiex.set_device @a
// CHECK-NEXT: aiex.control_packet_barrier {independent}
// CHECK-NEXT: aiex.control_packet_barrier {independent}
// CHECK-NEXT: aiex.control_packet_barrier
// CHECK-NEXT: aiex.control_packet_barrier
// CHECK-NEXT: }
// CHECK-LABEL: aie.runtime_sequence @plain
// CHECK-NEXT: aiex.npu.load_pdi {device_ref = @transport_a
// CHECK-NEXT: aiex.set_device @a
// CHECK-NEXT: aiex.control_packet_barrier {independent}
// CHECK-NEXT: aiex.control_packet_barrier {independent}
// CHECK-NEXT: aiex.control_packet_barrier
// CHECK-NEXT: aiex.control_packet_barrier {independent}
// CHECK-NEXT: aiex.control_packet_barrier
// CHECK-NEXT: }
// CHECK-LABEL: aie.runtime_sequence @teardown
// CHECK-NEXT: aiex.set_device @a
// CHECK-NEXT: aiex.control_packet_barrier {independent}
// CHECK-NEXT: aiex.control_packet_barrier
// CHECK-NEXT: }
// A configuration after a kept one in the same sequence starts from its own
// overlay preload: nothing tore the kept one down.
// CHECK-LABEL: aie.runtime_sequence @kept_then_plain
// CHECK-NEXT: aiex.npu.load_pdi {device_ref = @transport_a
// CHECK-NEXT: aiex.set_device @a
// CHECK: aiex.npu.load_pdi {device_ref = @transport_a
// CHECK-NEXT: aiex.set_device @a

module {
  aie.device(npu2_1col) @transport_a {} {aie.is_ctrl_pkt_overlay}
  aie.device(npu2_1col) @a {} {overlay = @transport_a}
  aie.device(npu2_1col) @main {
    aie.runtime_sequence @kept() {
      aiex.configure @a {} {keep}
    }
    aie.runtime_sequence @plain() {
      aiex.configure @a {}
    }
    aie.runtime_sequence @teardown() {
      aiex.npu.write_teardown @a {resident}
    }
    aie.runtime_sequence @kept_then_plain() {
      aiex.configure @a {} {keep}
      aiex.configure @a {}
    }
  }
}
