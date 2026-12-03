# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %python %s --device npu2 --kernel sample_select | aie-opt --pass-pipeline='builtin.module(aie-resource-stages)' | FileCheck %s --check-prefix=WIDE
# RUN: %python %s --device npu2col1 --kernel add | aie-opt --pass-pipeline='builtin.module(aie-resource-stages)' | FileCheck %s --check-prefix=ONE
# RUN: not %python %s --device npu2col1 --kernel sample_select 2>&1 | FileCheck %s --check-prefix=FULL

# A traced KernelDesign stream sends its trace out through a shim S2MM
# channel that its drains do not take. The placer fills the drains' channels
# from column 0, so the trace leaves through the far column.
# - On npu2, sample_select's two drains take column 0's two S2MM channels and
#   the trace leaves through column 7.
# - On one column, add's one drain leaves a channel for it.
# - sample_select's two drains on one column leave none, which is refused by
#   name before lowering.

# WIDE-DAG: aie.shim_dma_allocation @out0__shim_alloc(%shim_noc_tile_0_0, S2MM
# WIDE-DAG: aie.shim_dma_allocation @out1__shim_alloc(%shim_noc_tile_0_0, S2MM
# WIDE-DAG: %shim_noc_tile_7_0 = aie.tile(7, 0)
# WIDE-DAG: trace_buffer = #aie.trace_buffer

# ONE-DAG:  aie.shim_dma_allocation @out0__shim_alloc(%shim_noc_tile_0_0, S2MM
# ONE-DAG:  trace_buffer = #aie.trace_buffer

# FULL: tracing needs a shim S2MM channel to send the trace out, but the design's 2 drains take all 2 of the device's (1 column)

import argparse

from aie.iron import kernels
from aie.iron.algorithms import kernel_design as kd
from aie.iron.device import NPU2, NPU2Col1
from aie.iron.kernels import sample
from aie.utils.hostruntime import set_current_device
from aie.utils.trace import TraceConfig

parser = argparse.ArgumentParser(description="Print a traced KernelDesign stream.")
parser.add_argument("--device", choices=["npu2", "npu2col1"], required=True)
parser.add_argument("--kernel", choices=["add", "sample_select"], required=True)
args = parser.parse_args()

set_current_device(NPU2() if args.device == "npu2" else NPU2Col1())
fn = (
    kernels.add()
    if args.kernel == "add"
    else sample.sample_select(slice_size=512, chunk=256, k_max=64, max_ranges=0)
)
print(kd.KernelDesign(fn, calls=2)._build_stream((), TraceConfig(trace_size=16384)))
