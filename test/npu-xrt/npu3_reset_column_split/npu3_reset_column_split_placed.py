# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# Emits the design described in README.md: two configurations with cores in
# all three columns of an npu3 partition and flows that cross columns, and an
# entry device @main that configures and runs A, B, then A again.
#
#   python npu3_reset_column_split_placed.py > npu3_reset_column_split.mlir
import sys

import numpy as np

from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_

PROBLEM_SIZE = 1024
MEM_TILE_WIDTH = 64  # memtile slot, in elements
AIE_TILE_WIDTH = 32  # core buffer, in elements
DEPTH = 2


def configuration(name, src_col, dst_col, stages, in_mem=None, out_mem=None):
    """One device. `stages` lists ((col, row), k): each core adds k and passes
    the block on. `in_mem`/`out_mem` are memtile (col, row) positions to stage
    the input/output through, or None to go shim <-> core directly."""

    @device(AIEDevice.npu3, sym_name=name)
    def device_body():
        mem_tile_ty = np.ndarray[(MEM_TILE_WIDTH,), np.dtype[np.int32]]
        aie_tile_ty = np.ndarray[(AIE_TILE_WIDTH,), np.dtype[np.int32]]
        all_data_ty = np.ndarray[(PROBLEM_SIZE,), np.dtype[np.int32]]

        # AIE4 needs a controller_id on each shim tile that awaits tasks and
        # Control32 -> Controller32 packet flows as a return path. Every
        # column's task-completion tokens go to the root column's controller,
        # shim(0,0), where the uC that awaits them listens.
        shims = {}
        for col in sorted({0, src_col, dst_col}):
            shims[col] = tile(col, 0)
            shims[col].attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")(
                [0, col]
            )
        for col in sorted({src_col, dst_col}):
            for ctrl_ch in (0, 1):
                packetflow(
                    col,
                    shims[col],
                    WireBundle.Control32,
                    ctrl_ch,
                    [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}],
                )
        src_shim, dst_shim = shims[src_col], shims[dst_col]
        cores = [tile(*pos) for pos, _ in stages]

        # Input
        if in_mem is not None:
            mem = tile(*in_mem)
            of_in = object_fifo("in0", src_shim, mem, DEPTH, mem_tile_ty)
            of_core_in = object_fifo("in1", mem, cores[0], DEPTH, aie_tile_ty)
            object_fifo_link(of_in, of_core_in)
        else:
            of_in = of_core_in = object_fifo(
                "in0", src_shim, cores[0], DEPTH, aie_tile_ty
            )

        # Core to core
        hops = [of_core_in]
        for i in range(len(cores) - 1):
            hops.append(
                object_fifo(f"hop{i}", cores[i], cores[i + 1], DEPTH, aie_tile_ty)
            )

        # Output
        if out_mem is not None:
            mem = tile(*out_mem)
            of_core_out = object_fifo("out1", cores[-1], mem, DEPTH, aie_tile_ty)
            of_out = object_fifo("out0", mem, dst_shim, DEPTH, mem_tile_ty)
            object_fifo_link(of_core_out, of_out)
        else:
            of_out = of_core_out = object_fifo(
                "out0", cores[-1], dst_shim, DEPTH, aie_tile_ty
            )
        hops.append(of_core_out)

        def make_core(core_tile, fifo_in, fifo_out, k):
            @core(core_tile)
            def core_body():
                # Effective while(1)
                for _ in range_(sys.maxsize):
                    elem_in = fifo_in.acquire(ObjectFifoPort.Consume, 1)
                    elem_out = fifo_out.acquire(ObjectFifoPort.Produce, 1)
                    for j in range_(AIE_TILE_WIDTH):
                        elem_out[j] = elem_in[j] + k
                    fifo_in.release(ObjectFifoPort.Consume, 1)
                    fifo_out.release(ObjectFifoPort.Produce, 1)

        for i, (_, k) in enumerate(stages):
            make_core(cores[i], hops[i], hops[i + 1], k)

        @runtime_sequence(all_data_ty, all_data_ty)
        def sequence(inTensor, outTensor):
            in_task = shim_dma_single_bd_task(
                of_in, inTensor, sizes=[1, 1, 1, PROBLEM_SIZE], issue_token=True
            )
            out_task = shim_dma_single_bd_task(
                of_out, outTensor, sizes=[1, 1, 1, PROBLEM_SIZE], issue_token=True
            )
            dma_start_task(in_task, out_task)
            dma_await_task(in_task, out_task)


# The entry device: a pure dispatcher whose only loads are those of @cfga and
# @cfgb.
ENTRY = """  aie.device(npu3) @main {{
    aie.runtime_sequence @seq(%in: {ty}, %oa: {ty}, %ob: {ty}, %oa2: {ty}) {{
      aiex.configure @cfga {{
        aiex.run @sequence(%in, %oa) : ({ty}, {ty})
      }}
      aiex.configure @cfgb {{
        aiex.run @sequence(%in, %ob) : ({ty}, {ty})
      }}
      aiex.configure @cfga {{
        aiex.run @sequence(%in, %oa2) : ({ty}, {ty})
      }}
    }}
  }}
"""

with mlir_mod_ctx() as ctx:
    configuration(
        "cfga",
        src_col=0,
        dst_col=2,
        stages=[((0, 2), 1), ((1, 2), 0), ((2, 2), 0)],
        in_mem=(0, 1),
        out_mem=(2, 1),
    )
    configuration(
        "cfgb",
        src_col=2,
        dst_col=0,
        stages=[((2, 3), 1), ((1, 4), 1), ((0, 3), 0)],
    )
    assert ctx.module.operation.verify(), "module verification failed"
    text = str(ctx.module)

# aiex.run names the configurations' sequence.
assert text.count("aie.runtime_sequence(") == 2, text
text = text.replace("aie.runtime_sequence(", "aie.runtime_sequence @sequence(")
last = text.rstrip().rfind("}")
text = text[:last] + ENTRY.format(ty="memref<%dxi32>" % PROBLEM_SIZE) + "}\n"
print(text)
