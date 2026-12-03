# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# RUN: %pytest %s
"""A kernel factory refuses a size no kernel builds as Unresolvable, the
refusal an operator's compatible() reads, and a malformed argument as a
plain ValueError."""

import pytest
from aie.iron.device import NPU2Col1
from aie.iron.kernels import activation, sample
from aie.utils.compile.jit.operator import Unresolvable
from aie.utils.hostruntime import set_current_device


@pytest.mark.parametrize(
    "kwargs, why",
    [
        ({"slice_size": 1000, "chunk": 300}, "chunk must divide slice_size"),
        ({"slice_size": 1000, "chunk": 125}, "chunk must be even"),
        ({"slice_size": 32, "chunk": 32, "k_max": 64}, "at least k_max logits"),
    ],
)
def test_sample_select_refuses_a_size_as_unresolvable(kwargs, why):
    with pytest.raises(Unresolvable, match=why):
        sample.sample_select(**kwargs)


def test_sample_combine_refuses_unequal_slices_under_the_rule_as_unresolvable():
    with pytest.raises(Unresolvable, match="needs equal slices"):
        sample.sample_combine(
            columns=4, slice_size=1024, last_slice=512, probability_rule=True
        )


def test_a_tile_off_the_vector_step_is_unresolvable():
    with set_current_device(NPU2Col1()):
        with pytest.raises(Unresolvable, match="vector step"):
            activation.silu(tile_size=48)


@pytest.mark.parametrize(
    "factory, kwargs",
    [(sample.sample_select, {"chunk": 0}), (activation.silu, {"tile_size": 0})],
)
def test_a_malformed_argument_is_a_plain_value_error(factory, kwargs):
    with set_current_device(NPU2Col1()):
        with pytest.raises(ValueError) as raised:
            factory(**kwargs)
    assert not isinstance(raised.value, Unresolvable)
