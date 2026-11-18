//===- partition_reset_aie4.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -aie-npu-to-cert -split-input-file %s | FileCheck %s

// On AIE4 loading a PDI does not reset the array, so the configuration
// convert-aie-to-transaction generated (the tagged sequence) starts with the
// reset of the partition: core (0, 5) of npu3_1col is held in reset
// (Core_Control 0x9a3000, Reset bit 0x2) and read back before the
// configuration's own write. 0x11111111 = 286331153.

// CHECK-LABEL: aie.device(npu3_1col)
// CHECK: aiex.cert.maskpoll32(10104832, 3, 2)
// CHECK: aiex.cert.write32(4096, 286331153)
module {
  aie.device(npu3_1col) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x11111111 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
}

// -----

// Hand-written configuration, which only its name makes the configuration, is
// left as written.

// CHECK-LABEL: aie.device(npu3_1col)
// CHECK-NOT: maskpoll
// CHECK: aiex.cert.write32(4096, 286331153)
// CHECK-NOT: maskpoll
module {
  aie.device(npu3_1col) @main {
    aie.runtime_sequence @configure() {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x11111111 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
}

// -----

// A pure dispatcher's configuration stays empty: the device it loads resets
// the partition.

// CHECK-LABEL: aie.device(npu3_1col)
// CHECK-NOT: maskpoll
// CHECK: aiex.cert.section @cfg
// CHECK: aiex.cert.maskpoll32
// CHECK: aiex.cert.write32(4096, 286331153)
module {
  aie.device(npu3_1col) @cfg {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x11111111 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
  aie.device(npu3_1col) @main {
    %t = aie.tile(0, 0)
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
    }
    aie.runtime_sequence @seq() {
      aiex.npu.load_pdi {device_ref = @cfg}
    }
  }
}

// -----

// Other targets get no reset: loading a PDI resets the array there.

// CHECK-LABEL: aie.device(xcve3858)
// CHECK-NOT: maskpoll
// CHECK: aiex.cert.write32(4096, 286331153)
// CHECK-NOT: maskpoll
module {
  aie.device(xcve3858) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x11111111 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
}
