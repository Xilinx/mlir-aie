//===- entry_configures_others.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt -aie-npu-to-cert -split-input-file -verify-diagnostics %s

// An AIE4 entry that configures resources of its own may not also configure
// other devices: their configuration starts with a reset of the partition,
// which would undo the entry's.

module {
  aie.device(npu3) @cfg {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x22222222 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
  // expected-error @+1 {{the entry device configures resources of its own and also configures other devices}}
  aie.device(npu3) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x11111111 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
    aie.runtime_sequence @seq() {
      aiex.npu.load_pdi {device_ref = @cfg}
    }
  }
}

// -----

// The same for configuration written in line (--expand-load-pdis).

module {
  aie.device(npu3) @cfg {
    %t = aie.tile(0, 2)
    %l = aie.lock(%t, 0) {init = 1 : i32}
  }
  // expected-error @+1 {{the entry device configures resources of its own and also configures other devices}}
  aie.device(npu3) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x11111111 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
    aie.runtime_sequence @seq() {
      aiex.npu.write_reset
      aiex.npu.write_config @cfg
    }
  }
}

// -----

// On AIE4 configuration written in line starts with a reset of the partition,
// which uC 0 would write while the other uCs run.

module {
  aie.device(npu3) @cfg {
    %t = aie.tile(0, 2)
  }
  // expected-error @+1 {{configuration written in line is not supported in a program on more than one microcontroller}}
  aie.device(npu3) @main {
    aie.runtime_sequence @seq() {
      aiex.npu.write_reset
      aiex.npu.write_config @cfg
      aiex.cert.attach_to_group(2) {
        aiex.cert.job(5) {
          aiex.cert.write32(4096, 1)
        }
      }
    }
  }
}

// -----

// A pure dispatcher, whose generated configuration is empty, may load other
// devices.

module {
  aie.device(npu3) @cfg {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x22222222 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
  aie.device(npu3) @main {
    %t = aie.tile(0, 0)
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
    }
    aie.runtime_sequence @seq() {
      aiex.npu.load_pdi {device_ref = @cfg}
    }
  }
}

// -----

// On other targets the entry keeps its configuration as job 1.

module {
  aie.device(xcve3858) @cfg {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x22222222 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
  aie.device(xcve3858) @main {
    aie.runtime_sequence @configure() attributes {aie.generated_configure} {
      %a = arith.constant 4096 : i32
      %v = arith.constant 0x11111111 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
    aie.runtime_sequence @seq() {
      aiex.npu.load_pdi {device_ref = @cfg}
    }
  }
}
