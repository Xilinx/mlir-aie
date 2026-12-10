# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# RUN: %pytest %s
"""A kernel's declaration lives in the IR it is resolved into, never on the kernel."""

import numpy as np
import pytest

import aie.iron as iron
from aie.dialects.aie import AIEDevice, buffer, device, object_fifo, tile
from aie.extras.context import mlir_mod_ctx
from aie.iron import (
    CompileTime,
    ExternalFunction,
    In,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    Worker,
    kernels,
)
from aie.iron.controlflow import range_

SOURCE = 'extern "C" { void add_one(int* i, int* o, int n) {} }'


@pytest.fixture(autouse=True)
def _npu2(npu2_device):
    yield


def _add_one(tile_size=16, **kwargs):
    tile_ty = np.ndarray[(tile_size,), np.dtype[np.int32]]
    return ExternalFunction(
        "add_one",
        source_string=SOURCE,
        arg_types=[tile_ty, tile_ty, np.int32],
        **kwargs,
    )


def _declarations(text, name="add_one"):
    return [line for line in text.splitlines() if f"func.func private @{name}" in line]


def _calls(text, name="add_one"):
    return [line for line in text.splitlines() if f"func.call @{name}" in line]


def _module(*bodies):
    """One ``aie.device`` per body, each run inside its device."""
    with mlir_mod_ctx() as ctx:
        for i, body in enumerate(bodies):
            device(AIEDevice.npu2_1col, sym_name=f"dev{i}")(body)
    return str(ctx.module)


@iron.jit
def _chain(
    input: In,
    output: Out,
    *,
    kernels: CompileTime[object],
    num_elements: CompileTime[int],
):
    tile_size = kernels[0].tile_size(0)
    tensor_ty = np.ndarray[(num_elements,), np.dtype[np.int32]]
    tile_ty = np.ndarray[(tile_size,), np.dtype[np.int32]]
    fifos = [ObjectFifo(tile_ty, name=f"f{i}") for i in range(len(kernels) + 1)]

    def core_body(of_in, of_out, kernel):
        for _ in range_(num_elements // tile_size):
            a = of_in.acquire(1)
            b = of_out.acquire(1)
            kernel(a, b, tile_size)
            of_in.release(1)
            of_out.release(1)

    workers = [
        Worker(core_body, fn_args=[fifos[i].cons(), fifos[i + 1].prod(), kernel])
        for i, kernel in enumerate(kernels)
    ]

    def seq(a, b, of_in, of_out):
        of_in.fill(a)
        of_out.drain(b, wait=True)

    rt = Runtime(seq, [tensor_ty, tensor_ty, fifos[0].prod(), fifos[-1].cons()])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


def test_one_kernel_is_declared_in_every_generation():
    kernel = _add_one()
    for num_elements in (32, 64, 32):
        text = _chain.as_mlir(None, None, kernels=(kernel,), num_elements=num_elements)
        assert len(_declarations(text)) == 1
        assert len(_calls(text)) == 1


def test_equal_kernels_share_one_declaration():
    first, second = _add_one(), _add_one()
    assert first == second and first is not second
    text = _chain.as_mlir(None, None, kernels=(first, second), num_elements=32)
    assert len(_declarations(text)) == 1
    assert len(_calls(text)) == 2


def test_each_device_declares_its_own_copy():
    kernel = _add_one()
    text = _module(lambda: kernel.resolve(), lambda: kernel.resolve())
    assert len(_declarations(text)) == 2


def test_resolving_twice_in_one_scope_declares_once():
    kernel = _add_one()

    def body():
        kernel.resolve()
        kernel.resolve()

    assert len(_declarations(_module(body))) == 1


def test_same_name_different_signature_conflicts():
    def body():
        _add_one(16).resolve()
        _add_one(32).resolve()

    with pytest.raises(ValueError, match="conflicts.*signature"):
        _module(body)


def test_same_name_different_object_conflicts():
    def body():
        _add_one(object_file_name="first.o").resolve()
        _add_one(object_file_name="second.o").resolve()

    with pytest.raises(ValueError, match="conflicts.*link_with"):
        _module(body)


def test_same_name_different_stack_size_conflicts():
    def body():
        _add_one().resolve()
        _add_one(stack_size_override=2048).resolve()

    with pytest.raises(ValueError, match="conflicts.*stack_size_override"):
        _module(body)


@pytest.mark.parametrize("no_lock_acquires", [False, True])
def test_kernel_lock_effect_contract(no_lock_acquires):
    kernel = _add_one(no_lock_acquires=no_lock_acquires)
    text = _module(lambda: kernel.resolve())
    assert ("aie.no_lock_acquires" in text) == no_lock_acquires


def test_same_name_different_lock_effects_conflict():
    def body():
        _add_one().resolve()
        _add_one(no_lock_acquires=True).resolve()

    with pytest.raises(ValueError, match="conflicts.*no_lock_acquires"):
        _module(body)


def test_lock_effects_distinguish_kernel_identity():
    assert _add_one() != _add_one(no_lock_acquires=True)


def test_shared_object_binding_declares_lock_effects():
    kernel = _add_one()
    binding = kernel.object_file.bind(
        "add_one", kernel.arg_types(), no_lock_acquires=True
    )
    assert "aie.no_lock_acquires" in _module(lambda: binding.resolve())


@pytest.mark.parametrize(
    "factory",
    [
        kernels.core.conv_even,
        kernels.zero,
        kernels.norm.rms_norm_eps,
        kernels.eltwise.add_sized,
        kernels.eltwise.mul_sized,
        kernels.eltwise.passthrough,
        kernels.datamovement.rope,
        kernels.datamovement.row_addresses,
        kernels.activation.silu,
        kernels.linalg.mha,
        kernels.sample.sample_select,
        kernels.sample.sample_combine,
        kernels.fused_mm,
    ],
)
def test_llama_kernel_factories_declare_lock_effects(factory):
    kernel = factory()
    assert kernel.no_lock_acquires
    assert "aie.no_lock_acquires" in _module(lambda: kernel.resolve())


def test_symbol_owned_by_another_op_is_rejected():
    def body():
        tile_ty = np.ndarray[(16,), np.dtype[np.int32]]
        object_fifo("add_one", tile(0, 0), tile(0, 2), 2, tile_ty)
        _add_one().resolve()

    with pytest.raises(ValueError, match="already names a aie.objectfifo"):
        _module(body)


def test_call_before_resolve_is_rejected():
    def body():
        data = buffer(tile(0, 2), np.ndarray[(16,), np.dtype[np.int32]])
        _add_one()(data, data, 16)

    with pytest.raises(ValueError, match="must be resolved"):
        _module(body)


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"object_file_name": "other.o"}, "link_with"),
        ({"tile_size": 32}, "signature"),
        ({"stack_size_override": 2048}, "stack_size_override"),
    ],
)
def test_call_checks_existing_declaration(kwargs, field):
    def body():
        _add_one().resolve()
        data = buffer(tile(0, 2), np.ndarray[(16,), np.dtype[np.int32]])
        _add_one(**kwargs)(data, data, 16)

    with pytest.raises(ValueError, match=f"conflicts.*{field}"):
        _module(body)


def test_call_rejects_symbol_owned_by_another_op():
    def body():
        tile_ty = np.ndarray[(16,), np.dtype[np.int32]]
        object_fifo("add_one", tile(0, 0), tile(0, 2), 2, tile_ty)
        data = buffer(tile(0, 2), tile_ty)
        _add_one()(data, data, 16)

    with pytest.raises(ValueError, match="already names a aie.objectfifo"):
        _module(body)
