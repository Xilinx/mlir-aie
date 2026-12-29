# test_trace_unknown_opcode.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %python -m pytest %s -v

"""A byte that starts no trace command is skipped.

``convert_to_commands`` used to leave its cursor on such a byte and never
return. A trace that lost words can put one where a command is expected.
"""

import logging

import pytest
from aie.utils.trace.utils import convert_to_commands

UNKNOWN = [0xF1, 0xF2, 0xF3, 0xF5, 0xF6, 0xF7, *range(0xF8, 0xFE)]
# Single0(event2, +1) and Single0(event3, +2).
BEFORE = [0x21]
AFTER = [0x32]


def decode(byte_stream):
    return convert_to_commands([{"2,0": byte_stream}, {}, {}, {}])[0]["2,0"]


@pytest.mark.parametrize("byte", UNKNOWN, ids=hex)
def test_unknown_byte_is_skipped(byte, caplog):
    with caplog.at_level(logging.WARNING):
        commands = decode(BEFORE + [byte, byte] + AFTER)
    assert commands == decode(BEFORE + AFTER)
    assert "skipped 2 unknown trace bytes from tile 2,0" in caplog.text


def test_known_bytes_do_not_warn(caplog):
    with caplog.at_level(logging.WARNING):
        decode(BEFORE + [0xFE, 0xFF] + AFTER)
    assert not caplog.records
