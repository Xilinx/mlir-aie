# test_npu3_python_hooks.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# RUN: %pytest %s
"""npu3 (AIE4) in the device, compile, host-runtime and trace helpers.

None of this needs AIE4 hardware or an AIE4 Peano.
"""

import argparse

import numpy as np
import pytest

from aie.dialects._aie_enum_gen import (
    AIEArch,
    CoreEventAIE4,
    MemTileEventAIE4,
    ShimTileEventAIE4,
)
from aie.dialects.aie import AIEDevice
from aie.iron.device import NPU3, NPU3Col1, NPU3Col2, from_name
from aie.utils.compile import resolve_target_arch
from aie.utils.hostruntime import cli, set_current_device
from aie.utils.hostruntime.argparse import DEFAULT_DEV_CHOICES, add_compile_args
from aie.utils.trace.events import PacketType, get_events_for_device
from aie.utils.trace.parse import lookup_event_name_by_type


@pytest.mark.parametrize(
    "n_cols, cls", [(1, NPU3Col1), (2, NPU3Col2), (3, NPU3), (None, NPU3)]
)
def test_from_name_npu3(n_cols, cls):
    device = from_name("npu3", n_cols=n_cols)
    assert type(device) is cls
    assert device.arch is AIEArch.AIE4


@pytest.mark.parametrize("n_cols", [0, 4])
def test_from_name_npu3_column_range(n_cols):
    with pytest.raises(ValueError, match=r"1\.\.3"):
        from_name("npu3", n_cols=n_cols)


@pytest.mark.parametrize(
    "device, arch",
    [
        (NPU3(), "aie4"),
        (NPU3Col1(), "aie4"),
        (AIEDevice.npu3_2col, "aie4"),
        (from_name("npu1"), "aie2"),
        (from_name("npu2"), "aie2p"),
        (None, "aie2"),
    ],
)
def test_resolve_target_arch(device, arch):
    assert resolve_target_arch(device) == arch


@pytest.mark.parametrize(
    "device, name",
    [(NPU3Col1(), "npu3"), (from_name("npu1"), "npu"), (from_name("npu2"), "npu2")],
)
def test_runtime_device_name(device, name):
    assert cli._runtime_device_name(device) == name


def test_dev_choices_accept_npu3():
    assert "npu3" in DEFAULT_DEV_CHOICES
    parser = argparse.ArgumentParser()
    add_compile_args(parser, default_dev="npu2")
    assert parser.parse_args(["--dev", "npu3"]).dev == "npu3"


def test_npu3_trace_events():
    events = get_events_for_device("npu3_1col")
    assert events.CoreEvent is CoreEventAIE4
    assert events.MemTileEvent is MemTileEventAIE4
    assert events.ShimTileEvent is ShimTileEventAIE4
    assert events.MemEvent is None
    assert events.CoreEvent.TRUE == 1
    assert lookup_event_name_by_type(PacketType.MEM, 1, events) == "TRUE"
    assert lookup_event_name_by_type(PacketType.CORE, 1, events) == "TRUE"


def test_iron_kernels_bind_npu3():
    # aie.iron.kernels has AIE4 builds.
    from aie.iron.kernels._common import _bound_arch

    with set_current_device(NPU3Col1()):
        assert _bound_arch() == "aie4"
    with set_current_device(from_name("npu2")):
        assert _bound_arch() == "aie2p"


def test_iron_kernels_refuse_an_architecture_without_a_row(monkeypatch):
    from aie.iron.kernels import _common

    monkeypatch.delitem(_common.ARCH_TRAITS, "aie4")
    with set_current_device(NPU3Col1()):
        with pytest.raises(RuntimeError, match="no kernels for aie4"):
            _common._bound_arch()


# What aie4 cannot build, and the blocker its refusal names.
_AIE4_REFUSED = [
    *[
        (name, dict(use_lut=True), "VTANH")
        for name in ("gelu", "silu", "swiglu", "tanh", "sigmoid")
    ],
    *[
        (name, {}, r"mmul<4, 8, 8>")
        for name in ("conv2dk1", "conv2dk1_skip", "conv2dk1_skip_init", "conv2dk3")
    ],
    ("conv2dk3", dict(bias=True, table=True), r"mmul<4, 8, 8>"),
    ("conv2dk1_i8", dict(input_width=20, bias=True), r"mmul<4, 8, 8>"),
    ("bn_conv2dk3_dw", dict(input_width=20, bias=True), r"mmul<4, 8, 8>"),
    ("attention_i8", {}, r"mmul<4, 8, 8>"),
    ("mha", {}, "mha.cc"),
    ("mha_softmax", {}, "mha.cc"),
    ("mv", {}, "aie::accumulate"),
    ("cascade_mm", {}, "cascade"),
    ("cascade_mm_put", {}, "cascade"),
    *[
        (name, {}, "cascade")
        for name in (
            "bn_conv2dk1_partial_put_i8",
            "bn_conv2dk1_partial_get_relu_i8",
            "bn_conv2dk1_input_split_partial_put_ui8",
            "bn_conv2dk1_input_split_partial_skip_get",
        )
    ],
    ("rgba2gray", {}, "aie::accumulate"),
    ("add_weighted", {}, "aie::accumulate"),
    ("add_weighted", dict(dtype=np.int16), "aie::accumulate"),
    ("fused_mm", dict(b_col_maj=True), r"mmul<r, 8, 4>"),
]


def _ids(cases):
    return [f"{c[0]}-{'-'.join(c[1]) or 'default'}" for c in cases]


@pytest.mark.parametrize("name, kwargs, reason", _AIE4_REFUSED, ids=_ids(_AIE4_REFUSED))
def test_iron_kernels_refuse_what_aie4_cannot_build(name, kwargs, reason):
    from aie.iron import kernels

    factory = getattr(kernels, name)
    with set_current_device(NPU3Col1()):
        with pytest.raises(NotImplementedError, match=reason):
            factory(**kwargs)
    # The refusal is AIE4's alone.
    with set_current_device(from_name("npu2")):
        factory(**kwargs)


# Bad arguments to factories aie4 refuses: each is reported as such first.
_BAD_ARGUMENTS = [
    ("conv2dk3", dict(bias=True, stride=3)),
    ("conv2dk3", dict(bias=True, table=True, table_copies=3)),
    ("conv2dk1_i8", dict(input_width=20, bias=True, table=True, table_copies=3)),
    ("bn_conv2dk3_dw", dict(input_width=20, bias=True, table=True, table_copies=3)),
    ("mha", dict(window=-1)),
    ("mha", dict(fused=True, b_col_maj=True, accurate_exp2=True, group=3)),
    ("mha_softmax", dict(window=-1)),
    ("mv", dict(output_rows=64)),
    ("bn_conv2dk1_partial_put_i8", dict(oc_blocks=0)),
    ("fused_mm", dict(b_col_maj=True, mmul_shape=(4, 8, 4))),
]


@pytest.mark.parametrize("name, kwargs", _BAD_ARGUMENTS, ids=_ids(_BAD_ARGUMENTS))
def test_iron_kernels_check_arguments_before_refusing_aie4(name, kwargs):
    from aie.iron import kernels

    with set_current_device(NPU3Col1()):
        with pytest.raises(ValueError):
            getattr(kernels, name)(**kwargs)


@pytest.mark.parametrize(
    "query",
    [dict(arch="aie4"), dict(arch="aie4", pv=True), dict(device=NPU3Col1()), {}],
    ids=["arch", "arch-pv", "device", "bound"],
)
def test_mha_mac_dims_refuses_aie4(query):
    from aie.iron import kernels

    with set_current_device(NPU3Col1()):
        with pytest.raises(NotImplementedError, match="mha.cc"):
            kernels.mha.mac_dims(**query)
    # The query's own architecture decides, not the bound device's.
    with set_current_device(from_name("npu2")):
        with pytest.raises(NotImplementedError, match="mha.cc"):
            kernels.mha.mac_dims(arch="aie4")
    with set_current_device(NPU3Col1()):
        assert kernels.mha.mac_dims(arch="aie2p") == (4, 8, 8)


@pytest.mark.parametrize(
    "in_dt, out_dt",
    [
        (np.int8, np.int8),
        (np.int8, np.int16),
        (np.int8, np.int32),
        (np.int16, np.int16),
        (np.int16, np.int32),
    ],
)
def test_mm_takes_aie2p_tiles_on_aie4(in_dt, out_dt):
    # mm.cc builds mm_aie2p.h for AIE4.
    from aie.iron import kernels

    want = kernels.mm.mac_dims(in_dt, out_dt, arch="aie2p")
    with set_current_device(NPU3Col1()):
        fn = kernels.mm(input_dtype=in_dt, output_dtype=out_dt)
        assert fn.built_for_arch == "aie4"
        assert kernels.mm.mac_dims(in_dt, out_dt) == want


# Kernels that take aie_runtime_lib/AIE4 still construct; the tanh build is
# the VTANH one.
_AIE4_CONSTRUCTED = [
    ("tanh", {}),
    ("bf16_exp", {}),
    ("rgba2hue", {}),
    ("conv2dk1_i8", dict(input_width=40, bias=True, table=True)),
    ("conv2dk1_i8", dict(input_width=40, output_channels=8, bias=True, table=True)),
    ("bn_conv2dk3_dw", dict(input_width=40, bias=True, table=True)),
    ("bn_conv2dk3_dw_out_split", {}),
]


@pytest.mark.parametrize("name, kwargs", _AIE4_CONSTRUCTED, ids=_ids(_AIE4_CONSTRUCTED))
def test_iron_kernels_construct_runtime_lib_kernels_for_aie4(name, kwargs):
    from aie.iron import kernels

    with set_current_device(NPU3Col1()):
        assert getattr(kernels, name)(**kwargs).built_for_arch == "aie4"
