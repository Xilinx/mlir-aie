# test_core_turns_binding.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# RUN: %pytest %s
"""The placer's channel-turn rule, read from Python on IRON designs (no NPU).

A Worker reads two objectFIFOs forwarded through a mem tile; whether one DMA
channel of its core may serve them in turns is what the placer decides with
``ObjectFifoCreateOp::canTakeTurns`` and ``CoreTurns``, which
``object_fifo_can_take_turns`` and ``core_turns_refusal`` expose.
"""

import numpy as np
import pytest
from aie.dialects.aie import core_turns_refusal, object_fifo_can_take_turns
from aie.iron import ObjectFifo, Packet, Program, Runtime, Transport, Worker
from aie.iron.controlflow import if_, range_
from aie.iron.device import NPU2Col1

_OBJECT = np.ndarray[(16,), np.dtype[np.int32]]
_HOST = np.ndarray[(128,), np.dtype[np.int32]]


def _design(body, *, packet_b=False):
    """Build a Worker running ``body`` over fifos ``a`` and ``b``, and return its ops.

    Args:
        body: The Worker's body, taking the consumer handles of ``a`` and
            ``b``.
        packet_b: Route ``b`` from the shim as packets, with no mem tile,
            instead of forwarding it through one.

    Returns:
        The design's module, which owns the ops; its aie.objectfifo ops by
        name; and its aie.core op.
    """
    of_a_in = ObjectFifo(_OBJECT, depth=2, name="a_in")
    a = of_a_in.cons().forward(depth=2, name="a")
    if packet_b:
        b = ObjectFifo(
            _OBJECT, depth=2, name="b", transport=Transport.dma(packet=Packet())
        )
        b_source = b
    else:
        b_source = ObjectFifo(_OBJECT, depth=2, name="b_in")
        b = b_source.cons().forward(depth=2, name="b")
    worker = Worker(body, fn_args=[a.cons(), b.cons()])

    def sequence(x, y, a_in, b_in):
        a_in.fill(x)
        b_in.fill(y)

    rt = Runtime(sequence, [_HOST, _HOST, of_a_in.prod(), b_source.prod()])
    module = Program(NPU2Col1(), rt, workers=[worker]).resolve_program()
    device = next(
        op for op in module.body.operations if op.operation.name == "aie.device"
    )
    ops = [op.operation for op in device.regions[0].blocks[0].operations]
    fifos = {
        op.attributes["sym_name"].value: op for op in ops if op.name == "aie.objectfifo"
    }
    core = next(op for op in ops if op.name == "aie.core")
    return module, fifos, core


def _alternate(a, b):
    for _ in range_(8):
        a.acquire(1)
        a.release(1)
        b.acquire(1)
        b.release(1)


def test_alternating_forwarded_fifos_take_turns():
    _module, fifos, core = _design(_alternate)
    assert object_fifo_can_take_turns(fifos["a"])
    assert object_fifo_can_take_turns(fifos["b"])
    assert core_turns_refusal(core, ["a", "b"], True, [2, 2]) is None


def test_a_packet_fifo_takes_no_turns():
    _module, fifos, _core = _design(_alternate, packet_b=True)
    assert object_fifo_can_take_turns(fifos["a"])
    assert not object_fifo_can_take_turns(fifos["b"])


def test_a_branch_on_data_is_refused():
    def body(a, b):
        for _ in range_(8):
            held = a.acquire(1)
            with if_(held[0] > 0):
                b.acquire(1)
                b.release(1)
            a.release(1)

    _module, _fifos, core = _design(body)
    assert "depends on data" in core_turns_refusal(core, ["a", "b"], True, [2, 2])


def test_too_shallow_pools_are_refused():
    def body(a, b):
        for _ in range_(8):
            a.acquire(2)
            a.release(2)
            b.acquire(1)
            b.release(1)

    _module, _fifos, core = _design(body)
    assert core_turns_refusal(core, ["a", "b"], True, [3, 3]) is None
    assert "stalls the core" in core_turns_refusal(core, ["a", "b"], True, [1, 1])


def test_other_ops_are_refused():
    _module, fifos, core = _design(_alternate)
    with pytest.raises(TypeError, match="not an aie.objectfifo"):
        object_fifo_can_take_turns(core)
    with pytest.raises(TypeError, match="not an aie.core"):
        core_turns_refusal(fifos["a"], ["a", "b"], True, [2, 2])
    with pytest.raises(ValueError, match="one depth per objectFIFO"):
        core_turns_refusal(core, ["a", "b"], True, [2])
