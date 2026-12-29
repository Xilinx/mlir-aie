# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %python %s %t.params | FileCheck %s

# Two commands, each a runtime sequence of its own with its own scratchpad:
# @shared, which both read, takes slot 0, and @a, which only `first` reads, and
# @b, which only `second` reads, share slot 1. Each command's scratchpad holds
# its own parameters, and refuses another command's, whose slot it may share,
# and @unused, which no command reads and so has no slot. A scratchpad made
# without a command name is refused, since the module has two.

import argparse

import numpy as np

from aie._mlir_libs._parameter_scratchpad import ParameterScratchpad
from aie.dialects import aie, aiex  # noqa: F401 (registers what SOURCE uses)
from aie.ir import Context, Location, Module
from aie.passmanager import PassManager

SOURCE = """
aiex.scratchpad_parameter @a : i32
aiex.scratchpad_parameter @b : i32
aiex.scratchpad_parameter @shared : i32
aiex.scratchpad_parameter @unused : i32
aie.device(npu2) @design_a {
  %t = aie.tile(0, 0)
  aie.shim_dma_allocation @in_a (%t, MM2S, 0)
  aie.runtime_sequence @seq_a(%in: memref<1024xi32>) {
    %mcpy_task_0 = aiex.dma_configure_task_for @in_a {
      aie.dma_bd(%in : memref<1024xi32> offset = 0 len = 64) {bd_id = 0 : i32, offset_parameter = @a}
      aie.end
    }
    aiex.dma_start_task(%mcpy_task_0)
    aiex.dma_free_task(%mcpy_task_0)
    %mcpy_task_1 = aiex.dma_configure_task_for @in_a {
      aie.dma_bd(%in : memref<1024xi32> offset = 0 len = 64) {bd_id = 1 : i32, offset_parameter = @shared}
      aie.end
    }
    aiex.dma_start_task(%mcpy_task_1)
    aiex.dma_free_task(%mcpy_task_1)
  }
}
aie.device(npu2) @design_b {
  %t = aie.tile(0, 0)
  aie.shim_dma_allocation @in_b (%t, MM2S, 0)
  aie.runtime_sequence @seq_b(%in: memref<1024xi32>) {
    %mcpy_task_0 = aiex.dma_configure_task_for @in_b {
      aie.dma_bd(%in : memref<1024xi32> offset = 0 len = 64) {bd_id = 0 : i32, offset_parameter = @b}
      aie.end
    }
    aiex.dma_start_task(%mcpy_task_0)
    aiex.dma_free_task(%mcpy_task_0)
    %mcpy_task_1 = aiex.dma_configure_task_for @in_b {
      aie.dma_bd(%in : memref<1024xi32> offset = 0 len = 64) {bd_id = 1 : i32, offset_parameter = @shared}
      aie.end
    }
    aiex.dma_start_task(%mcpy_task_1)
    aiex.dma_free_task(%mcpy_task_1)
  }
}
aie.device(npu2) @main {
  aie.runtime_sequence @first(%in: memref<1024xi32>) {
    aiex.configure @design_a {
      aiex.run @seq_a(%in) : (memref<1024xi32>)
    }
  }
  aie.runtime_sequence @second(%in: memref<1024xi32>) {
    aiex.configure @design_b {
      aiex.run @seq_b(%in) : (memref<1024xi32>)
    }
  }
}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("params", help="where the lowering writes params.txt")
    args = parser.parse_args()

    with Context(), Location.unknown():
        module = Module.parse(SOURCE)
        PassManager.parse(
            "builtin.module(aie-lower-scratchpad-parameters"
            f"{{output-params-file={args.params}}})"
        ).run(module.operation)

    # CHECK: first ['a', 'shared'] a=7 at 1 shared=9 at 0
    # CHECK: second ['b', 'shared'] b=8 at 1 shared=9 at 0
    for command, name, value in (("first", "a", 7), ("second", "b", 8)):
        table = np.zeros(2, dtype=np.uint32)
        params = ParameterScratchpad(table, args.params, f"main:{command}")
        params.write_bytes(name, np.int32(value).tobytes())
        params.write_bytes("shared", np.int32(9).tobytes())
        print(
            command,
            sorted(params.names()),
            f"{name}={value} at {list(table).index(value)}",
            f"shared=9 at {list(table).index(9)}",
        )

    # CHECK: refused: ParameterScratchpad: command 'main:first' does not read parameter 'b'
    table = np.zeros(2, dtype=np.uint32)
    params = ParameterScratchpad(table, args.params, "main:first")
    try:
        params.write_bytes("b", np.int32(8).tobytes())
    except RuntimeError as error:
        print("refused:", error)

    # CHECK: refused slot: ParameterScratchpad: command 'main:first' does not read parameter 'b'
    # CHECK: refused read: ParameterScratchpad: command 'main:first' does not read parameter 'b'
    for method in ("slot", "read"):
        try:
            getattr(params, method)("b")
        except RuntimeError as error:
            print(f"refused {method}:", error)

    # A strided buffer is refused, not copied: the scratchpad would write the copy.
    # CHECK: strided: TypeError
    try:
        ParameterScratchpad(
            np.zeros(4, dtype=np.uint32)[::2], args.params, "main:first"
        )
    except TypeError as error:
        print("strided:", type(error).__name__)

    # CHECK: refused: ParameterScratchpad: no command reads parameter 'unused', so it has no slot
    try:
        params.write_bytes("unused", np.int32(1).tobytes())
    except RuntimeError as error:
        print("refused:", error)

    # CHECK: unnamed: ParameterScratchpad: '{{.*}}' lists 2 commands, whose parameters may share slots: name the one this scratchpad is for, of main:first, main:second
    try:
        ParameterScratchpad(np.zeros(2, dtype=np.uint32), args.params)
    except RuntimeError as error:
        print("unnamed:", error)


if __name__ == "__main__":
    main()
