# test_trace_aie4.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %pytest %s
"""Trace setup and trace-configuration parsing for npu3 (AIE4)."""

from aie.dialects.aie import AIEDevice, device, get_target_model
from aie.dialects.aiex import npu_write32, runtime_sequence
from aie.ir import Context, InsertionPoint, Location, Module
from aie.iron import Program, Runtime, Worker
from aie.iron.device import NPU1Col1, NPU3Col1
from aie.utils.trace.events import PacketType, get_events_for_device
from aie.utils.trace.parse import lookup_event_name_by_type, parse_mlir_trace_events


def _write32(address, value, col=None, row=None):
    return (address, value, col, row)


def _module(writes):
    """Build an npu3 module whose runtime sequence holds the given writes."""
    with Context(), Location.unknown():
        module = Module.create()
        with InsertionPoint(module.body):

            @device(AIEDevice.npu3)
            def device_body():
                @runtime_sequence(sym_name="seq")
                def seq():
                    for address, value, col, row in writes:
                        npu_write32(address, value, column=col, row=row)

        return str(module)


def test_parse_aie4_trace_unit_registers():
    # Each AIE4 trace unit has its own registers: Trace0 (core events) and
    # Trace1 (memory and DMA events) of a compute tile, Trace_A of a memtile
    # and of a shim.
    core_event1 = get_target_model(AIEDevice.npu3).get_tile_address(1, 2) + 0xA00E4
    mlir = _module(
        [
            _write32(0xA00D0, 1, col=1, row=2),  # Trace0_Control0: mode 1
            _write32(0xA00E0, 0x0035463E, col=1, row=2),  # Trace0_Event0
            _write32(core_event1, 0x11),  # Trace0_Event1, absolute address
            _write32(0xA0100, 155, col=1, row=2),  # Trace1_Event0
            _write32(0x120, 106, col=1, row=1),  # memtile Trace_A_Event0
            _write32(0x4130, 248, col=1, row=0),  # shim Trace_A_Event0
            # Another tile type's trace register offset is not a trace write.
            _write32(0xA00E0, 0x7F, col=1, row=1),
        ]
    )

    pid_events, trace_modes, events = parse_mlir_trace_events(mlir)

    assert pid_events[PacketType.CORE] == {"2,1": [62, 70, 53, 0, 17, 0, 0, 0]}
    assert pid_events[PacketType.MEM] == {"2,1": [155, 0, 0, 0, 0, 0, 0, 0]}
    assert pid_events[PacketType.MEMTILE] == {"1,1": [106, 0, 0, 0, 0, 0, 0, 0]}
    assert pid_events[PacketType.SHIMTILE] == {"0,1": [248, 0, 0, 0, 0, 0, 0, 0]}
    assert trace_modes == [{"2,1": 1}, {}, {}, {}]
    assert events.CoreEvent is get_events_for_device("npu3").CoreEvent


def test_aie4_memory_trace_reports_core_events():
    events = get_events_for_device("npu3")
    assert (
        lookup_event_name_by_type(PacketType.MEM, 155, events)
        == "DMA_S2MM_0_START_TASK"
    )
    assert lookup_event_name_by_type(PacketType.CORE, 62, events) == "INSTR_EVENT_0"


def _traced_program(device, events):
    worker = Worker(None)
    program = Program(device, Runtime(lambda: None, []), workers=[worker])
    # The default core events include stream-switch port events, which AIE4
    # does not model yet.
    program.enable_trace(
        trace_size=8192,
        workers=[worker],
        coretile_events=[events.CoreEvent.INSTR_EVENT_0],
    )
    return str(program.resolve_program())


def test_iron_trace_broadcasts():
    # AIE4 traces start and stop on broadcast channels 3 and 4; other
    # devices keep the defaults, 15 and 14.
    aie4 = _traced_program(NPU3Col1(), get_events_for_device("npu3"))
    assert "aie.trace.start broadcast = 3" in aie4
    assert "aie.trace.stop broadcast = 4" in aie4
    aie2 = _traced_program(NPU1Col1(), get_events_for_device("npu1"))
    assert "aie.trace.start broadcast = 15" in aie2
    assert "aie.trace.stop broadcast = 14" in aie2
