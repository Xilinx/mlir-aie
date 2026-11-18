//===- npu3_write_reset.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// On AIE4 loading a PDI does not reset the array, so the load of an empty
// device ahead of each configuration would reset nothing. Each load becomes an
// aiex.npu.write_reset and its write_config: no @empty_N device, and no
// trailing reset (a written reset is never skipped). Control packets cannot
// carry the reset, so the expansion to control packets is still refused.

// RUN: aie-opt --split-input-file --verify-diagnostics --aie-expand-load-pdi %s | FileCheck %s
// RUN: aie-opt --split-input-file --aie-expand-load-pdi="teardown=true init-entry=true" %s | FileCheck %s --check-prefix=INIT
// RUN: not aie-opt --split-input-file --aie-expand-load-pdi="ctrl-pkt=true" %s 2>&1 | FileCheck %s --check-prefix=CTRLPKT

// CHECK-NOT: @empty_
// CHECK-LABEL: aie.device(npu3_1col) {
// CHECK: aie.runtime_sequence @seq
// CHECK-NEXT: aiex.npu.write_reset
// CHECK-NEXT: aiex.npu.write_config @a
// CHECK-NEXT: aiex.npu.write_reset
// CHECK-NEXT: aiex.npu.write_config @b
// CHECK-NEXT: aiex.npu.write_reset
// CHECK-NEXT: aiex.npu.write_config @a
// CHECK-NEXT: }

// Under teardown with an init entry, the one reset moves to reconfig_init.
// INIT-NOT: @empty_
// INIT-LABEL: aie.device(npu3_1col) {
// INIT: aie.runtime_sequence @reconfig_init() {
// INIT-NEXT: aiex.npu.write_reset
// INIT-NEXT: }
// INIT: aie.runtime_sequence @seq
// INIT-NEXT: aiex.npu.write_config @a
// INIT-NEXT: aiex.npu.write_teardown @a
// INIT-NEXT: aiex.npu.write_config @b
// INIT-NEXT: aiex.npu.write_teardown @b
// INIT-NEXT: aiex.npu.write_config @a
// INIT-NEXT: aiex.npu.write_teardown @a
// INIT-NEXT: }

module {
  aie.device(npu3_1col) @a {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
  }
  aie.device(npu3_1col) @b {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 2 : i32}
  }
  aie.device(npu3_1col) @main {
    %t = aie.tile(0, 0)
    aie.runtime_sequence @seq(%arg0: memref<1xi32>) {
      // CTRLPKT: error: 'aiex.npu.load_pdi' op cannot be expanded to control packets on AIE4: a PDI load does not reset the array, and control packets cannot carry the reset
      aiex.npu.load_pdi {device_ref = @a}
      aiex.npu.load_pdi {device_ref = @b}
      aiex.npu.load_pdi {device_ref = @a}
    }
  }
}

// -----

// A load_pdi that is not expanded is left alone.
// CHECK-NOT: @empty
// CHECK-NOT: write_reset
// CHECK: aiex.npu.load_pdi {device_ref = @config, expand_mode = 0 : i32}
// CHECK-NOT: @empty
module {
  aie.device(npu3) @config {
    %t02 = aie.tile(0, 2)
  }
  aie.device(npu3) @main {
    aie.runtime_sequence @seq() {
      aiex.npu.load_pdi {device_ref = @config, expand_mode = 0 : i32}
    }
  }
}
