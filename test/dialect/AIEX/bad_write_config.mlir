//===- bad_write_config.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// npu.write_config writes over whatever the array holds, so it must follow a
// reset the firmware runs: a load of an empty device's PDI other than the one
// it loaded last. Ahead of a sequence's first load that is its last load, as
// the host runs the sequence again on each dispatch.

// RUN: aie-opt --split-input-file --verify-diagnostics %s

module {
  aie.device(npu2_1col) @init {
    %t = aie.tile(0, 2)
  }
  aie.device(npu2_1col) @main {
    aie.runtime_sequence() {
      // expected-error @+1 {{must follow the load_pdi that resets the array}}
      aiex.npu.write_config @init
    }
  }
}

// -----

module {
  aie.device(npu2_1col) @init {
    %t = aie.tile(0, 2)
  }
  aie.device(npu2_1col) @main {
    aie.runtime_sequence() {
      aiex.npu.load_pdi {device_ref = @init}
      // expected-error @+1 {{must follow a load_pdi of an empty device}}
      aiex.npu.write_config @init
      aiex.npu.load_pdi {device_ref = @main}
    }
  }
}

// -----

// A reset device may hold only empty sequences, as the transaction conversion
// leaves; one that writes configures the array.
module {
  aie.device(npu2_1col) @init {
    %t = aie.tile(0, 2)
  }
  aie.device(npu2_1col) @empty_0 {
    aie.runtime_sequence @configure() {
      %a = arith.constant 2224128 : i32
      %v = arith.constant 1 : i32
      aiex.npu.write32(%a, %v) : i32, i32
    }
  }
  aie.device(npu2_1col) @main {
    aie.runtime_sequence() {
      aiex.npu.load_pdi {device_ref = @empty_0}
      // expected-error @+1 {{must follow a load_pdi of an empty device}}
      aiex.npu.write_config @init
      aiex.npu.load_pdi {device_ref = @main}
    }
  }
}

// -----

module {
  aie.device(npu2_1col) @empty_0 {
  }
  aie.device(npu2_1col) @empty_1 {
  }
  aie.device(npu2_1col) @main {
    aie.runtime_sequence() {
      aiex.npu.load_pdi {device_ref = @empty_0}
      // expected-error @+1 {{@missing is not a device}}
      aiex.npu.write_config @missing
      aiex.npu.load_pdi {device_ref = @empty_1}
    }
  }
}

// -----

module {
  aie.device(npu2_1col) @empty_0 {
  }
  aie.device(npu2_1col) @empty_1 {
  }
  aie.device(npu2_1col) @init {
    %t = aie.tile(0, 2)
  }
  aie.device(npu2_1col) @main {
    aie.runtime_sequence() {
      // expected-note @+1 {{the PDI is loaded here}}
      aiex.npu.load_pdi {device_ref = @empty_0}
      aiex.npu.write_config @init
      aiex.npu.load_pdi {device_ref = @empty_0}
      // expected-error @+1 {{follows a load_pdi the firmware skips}}
      aiex.npu.write_config @init
      aiex.npu.load_pdi {device_ref = @empty_1}
    }
  }
}

// -----

module {
  aie.device(npu2_1col) @empty_0 {
  }
  aie.device(npu2_1col) @init {
    %t = aie.tile(0, 2)
  }
  aie.device(npu2_1col) @main {
    aie.runtime_sequence() {
      // expected-note @+1 {{the PDI is loaded here}}
      aiex.npu.load_pdi {device_ref = @empty_0}
      // expected-error @+1 {{follows a load_pdi the firmware skips}}
      aiex.npu.write_config @init
    }
  }
}

// -----

// With `after`, the array holds that device's configuration, torn down just
// before.
module {
  aie.device(npu2_1col) @empty {
  }
  aie.device(npu2_1col) @a {
    %t = aie.tile(0, 2)
  }
  aie.device(npu2_1col) @b {
    %t = aie.tile(0, 2)
  }
  aie.device(npu2_1col) @main {
    aie.runtime_sequence() {
      aiex.npu.load_pdi {device_ref = @empty}
      aiex.npu.write_config @a
      aiex.npu.write_teardown @a
      // expected-error @+1 {{follows @b, but the write_teardown of @b does not come just before it}}
      aiex.npu.write_config @a after @b
      aiex.npu.write_teardown @a
    }
  }
}

// -----

// Another configuration written between the teardown and the write rewrites
// what @a left.
module {
  aie.device(npu2_1col) @empty_0 {
  }
  aie.device(npu2_1col) @empty_1 {
  }
  aie.device(npu2_1col) @a {
    %t = aie.tile(0, 2)
  }
  aie.device(npu2_1col) @b {
    %t = aie.tile(0, 2)
  }
  aie.device(npu2_1col) @c {
    %t = aie.tile(0, 2)
  }
  aie.device(npu2_1col) @main {
    aie.runtime_sequence() {
      aiex.npu.load_pdi {device_ref = @empty_0}
      aiex.npu.write_config @a
      aiex.npu.write_teardown @a
      aiex.npu.write_config @c
      // expected-error @+1 {{follows @a, but the write_teardown of @a does not come just before it}}
      aiex.npu.write_config @b after @a
      aiex.npu.load_pdi {device_ref = @empty_1}
    }
  }
}

// -----

// The first dispatch runs the sequence's first write on what was there
// before, not on the teardown that ends the sequence.
module {
  aie.device(npu2_1col) @a {
    %t = aie.tile(0, 2)
  }
  aie.device(npu2_1col) @main {
    aie.runtime_sequence() {
      // expected-error @+1 {{follows @a, but the write_teardown of @a does not come just before it}}
      aiex.npu.write_config @a after @a
      aiex.npu.write_teardown @a
    }
  }
}
