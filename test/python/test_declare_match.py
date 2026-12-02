# test_declare_match.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# RUN: %pytest %s
"""``Select`` and ``when=`` deciding by an enum parameter's value (``Match``) — no NPU required."""

from __future__ import annotations

from enum import StrEnum

import pytest
from aie.utils.compile.jit.markers import In, Out
from aie.utils.compile.jit.operator import Operator
from aie.utils.compile.jit.params import Match, Select, param, tunable


class Mode(StrEnum):
    NORMALIZED = "normalized"
    ONLINE = "online"


class Scores(Operator):
    M: int = param()
    K: int = param(default=4)
    mode: Mode = param(default=Mode.NORMALIZED, array=True)
    x = In(Select(Match(mode, Mode.ONLINE), (M, K), (M,)))
    state = Out(M, when=Match(mode, Mode.ONLINE))
    y = Out(M)


def test_a_match_picks_the_select_branch_by_the_enum_value():
    assert Scores.x.of(Scores(M=8)).shape == (8,)
    assert Scores.x.of(Scores(M=8, mode=Mode.ONLINE)).shape == (8, 4)


def test_infer_expands_a_select_by_its_match_and_reprs_it():
    online = Scores.declaration.infer({"x": (8, 4)}, mode=Mode.ONLINE)
    assert (online["M"], online["K"]) == (8, 4)
    assert Scores.declaration.infer({"x": (8,)})["M"] == 8
    assert "In(Select(Match(mode, <Mode.ONLINE: 'online'>), (M, K), (M)))" == repr(
        Scores.x
    )


def test_a_match_decides_whether_its_operand_exists():
    online = Scores(M=8, mode=Mode.ONLINE)
    assert Scores.state.of(online).shape == (8,)
    with pytest.raises(
        AttributeError,
        match="declared when=Match\\(mode, .*ONLINE.*\\), which does not hold on this instance",
    ):
        Scores(M=8).state


def test_every_enum_value_is_truthy_so_a_bare_flag_cannot_tell_them_apart():
    assert all(bool(mode) for mode in Mode)
    assert [Match(Scores.mode, Mode.ONLINE).holds(mode) for mode in Mode] == [
        False,
        True,
    ]


def test_an_operator_declared_under_a_match_infers_the_value_from_an_operand():
    class Gated(Operator):
        M: int = param()
        mode: Mode = param(default=Mode.NORMALIZED, array=True)
        x = In(M)
        carry = In(M, when=Match(mode, Mode.ONLINE))
        y = Out(M)

    found = Gated.declaration.infer({"x": (8,), "carry": (8,)})
    assert (found["M"], found["mode"]) == (8, Mode.ONLINE)
    assert "mode" not in Gated.declaration.infer({"x": (8,)})
    with pytest.raises(TypeError, match="carry= is an operand only where mode is"):
        Gated.declaration.infer({"x": (8,), "carry": (8,)}, mode=Mode.NORMALIZED)
    with pytest.raises(TypeError, match="takes carry="):
        Gated.declaration.infer({"x": (8,)}, mode=Mode.ONLINE)


def test_a_match_on_a_tunable_is_refused():
    with pytest.raises(TypeError, match="must be a param\\(\\)"):

        class Bad(Operator):
            M: int = param()
            mode: Mode = tunable(default=Mode.NORMALIZED, domain=Mode)
            x = In(M, when=Match(mode, Mode.ONLINE))
