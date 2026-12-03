# test_declare_optional_tunable.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# RUN: %pytest %s
"""A tunable whose resolved value may be None (``tunable(optional=True)``) — no NPU required."""

from __future__ import annotations

from enum import Enum

import pytest
from aie.iron.device import NPU2Col4
from aie.utils.compile.jit.markers import In, Out
from aie.utils.compile.jit.operator import Operator, Unresolvable
from aie.utils.compile.jit.params import param, tunable


class Split(Enum):
    ROWS = "rows"


class Before(Operator):
    M: int = param()
    tile: int | None = tunable()
    x = In(M)
    y = Out(M)

    def resolve(self, dev):
        return self.replace(tile=self.tile or 16)


class WithSplit(Operator):
    M: int = param()
    tile: int | None = tunable()
    split: Split | None = tunable(optional=True, domain=(None, Split.ROWS))
    x = In(M)
    y = Out(M)

    def resolve(self, dev):
        return self.replace(tile=self.tile or 16)


DEV = NPU2Col4()


def keyed(key: tuple) -> list[str]:
    """Return the parameter names a key holds, past its class and device."""
    return [entry[0] for entry in key[2:]]


def test_an_optional_tunable_resolves_to_none_and_its_operator_keeps_its_name_and_key():
    op = WithSplit(M=8).resolved(DEV)
    assert op.split is None and op.tile == 16
    before = Before(M=8).resolved(DEV)
    assert repr(op).replace("WithSplit", "Before") == repr(before)
    assert keyed(op.array_key()) == keyed(before.array_key())
    assert op.array_key()[1:] == before.array_key()[1:]
    assert op.design_key()[1] == before.design_key()[1]


def test_an_optional_tunable_given_a_value_is_in_the_name_and_key():
    op = WithSplit(M=8, split=Split.ROWS).resolved(DEV)
    assert op.split is Split.ROWS
    assert "split=<Split.ROWS: 'rows'>" in repr(op)
    assert "split" in keyed(op.array_key())
    assert op.array_key() != WithSplit(M=8).resolved(DEV).array_key()
    assert op.design_key() != WithSplit(M=8).resolved(DEV).design_key()


def test_a_tunable_that_is_not_optional_still_refuses_none():
    class Unset(Operator):
        M: int = param()
        tile: int | None = tunable()
        x = In(M)
        y = Out(M)

        def resolve(self, dev):
            return self.replace()

    with pytest.raises(Unresolvable, match="left \\['tile'\\] unset"):
        Unset(M=8).resolved(DEV)


def test_none_in_a_domain_asks_for_an_optional_tunable():
    with pytest.raises(TypeError, match="only an optional=True tunable"):
        tunable(domain=(None, Split.ROWS))
    assert tunable(optional=True, domain=(None, Split.ROWS)).optional
