# test_iron_jit_full_elf.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# RUN: %run_on_npu2% %pytest %s
# REQUIRES: xrt_python_bindings

"""End-to-end tests for the full-ELF @iron.jit path (issue #3148).

``@iron.jit(full_elf=True)`` compiles a design to a single self-contained ELF
(PDIs + TXN control code) instead of an xclbin + insts pair, and runs it through
the full-ELF ``XRTHostRuntime`` path (``pyxrt.hw_context(dev, pyxrt.elf(...))``
+ ``run.set_arg`` + ``run.start``).  Full ELF is an NPU2 feature.

Coverage:
- @iron.jit(full_elf=True) transparent compile + run + verify
- npu.load_pdi is generated when the runtime does not configure a device
- AOT compile(full_elf_path=...) writes a single ELF and no xclbin/insts
- Full-ELF result matches the same design on the default xclbin path
- Trace on the full-ELF path, and a TraceConfig reused across both paths
- A Program composing several device configurations compiles to a full ELF
  without asking, and its kernel is reused from the in-process cache
- The same Program loading its configurations as control packets
"""

import os

import numpy as np
import pytest

import aie.iron as iron
from aie.iron import (
    CompilableDesign,
    CompileTime,
    DeviceConfiguration,
    In,
    InOut,
    Out,
    ObjectFifo,
    Program,
    Runtime,
    Worker,
)
from aie.iron.controlflow import range_
from aie.iron.device import NPU2Col1
from aie.utils import tensor
from aie.utils.benchmark import run_iters
from aie.utils.trace import TraceConfig, parse_trace
from aie.utils.trace.parse import DEFAULT_KERNEL

_TILE_SIZE = 16


def _add_const_design(input_buf, output_buf, N, add_value):
    """Add ``add_value`` to every element of a length-N int32 vector."""
    tile_ty = np.ndarray[(_TILE_SIZE,), np.dtype[np.int32]]
    tensor_ty = np.ndarray[(N,), np.dtype[np.int32]]

    of_in = ObjectFifo(tile_ty, name="in")
    of_out = ObjectFifo(tile_ty, name="out")

    def core_body(of_in, of_out):
        for _ in range_(N // _TILE_SIZE):
            elem_in = of_in.acquire(1)
            elem_out = of_out.acquire(1)
            for i in range_(_TILE_SIZE):
                elem_out[i] = elem_in[i] + add_value
            of_in.release(1)
            of_out.release(1)

    worker = Worker(core_body, fn_args=[of_in.cons(), of_out.prod()])

    def sequence(a, b, in_h, out_h):
        in_h.fill(a)
        out_h.drain(b, wait=True)

    rt = Runtime(sequence, [tensor_ty, tensor_ty, of_in.prod(), of_out.cons()])
    return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()


_N = 1024


@pytest.fixture(scope="session")
def input_array():
    return iron.arange(_N, dtype=np.int32)


@iron.jit(full_elf=True)
def add_const_full_elf(
    input_buf: In, output_buf: Out, *, N: CompileTime[int], add_value: CompileTime[int]
):
    return _add_const_design(input_buf, output_buf, N=N, add_value=add_value)


@pytest.mark.parametrize("add_value", [1, 5, 100])
def test_full_elf_correct_output(input_array, add_value):
    """@iron.jit(full_elf=True) compiles to one ELF and runs correctly."""
    output = iron.zeros(_N, dtype=np.int32, device="npu")
    add_const_full_elf(input_array, output, N=_N, add_value=add_value)
    output.to("cpu")
    np.testing.assert_array_equal(output.numpy(), input_array.numpy() + add_value)


def test_full_elf_splits_its_dispatch_into_overhead_and_npu_time(input_array):
    """A full ELF carries aiecc's empty sequence, which the benchmark dispatches."""
    output = iron.zeros(_N, dtype=np.int32, device="npu")
    design = add_const_full_elf.specialize(N=_N, add_value=2)
    result = run_iters(design, input_array, output, warmup=3, iters=20)
    output.to("cpu")
    np.testing.assert_array_equal(output.numpy(), input_array.numpy() + 2)
    assert result.dispatch is not None and result.npu is not None
    assert result.dispatch_overhead is not None
    assert result.dispatch_overhead.median_us < result.dispatch.median_us


def test_full_elf_injects_load_pdi(input_array):
    """The full-ELF path configures an otherwise unconfigured runtime."""
    mlir = add_const_full_elf.as_mlir(input_array, None, N=_N, add_value=1)
    assert mlir.count("npu.load_pdi") == 1


def test_full_elf_aot_single_elf(tmp_path):
    """AOT compile(full_elf_path=...) writes one ELF and returns (elf, None)."""
    elf_path = tmp_path / "design.elf"
    design = add_const_full_elf.specialize(N=_N, add_value=3)
    elf, insts = design.compile(full_elf_path=str(elf_path))
    assert insts is None
    assert elf_path.exists()
    # A full ELF is self-contained: no sibling xclbin / insts.bin.
    assert not (tmp_path / "final.xclbin").exists()
    assert not (tmp_path / "insts.bin").exists()


def test_full_elf_matches_xclbin_path(input_array):
    """Full-ELF output is identical to the default xclbin+insts path.

    The full-ELF design is derived from the xclbin one with
    ``specialize(full_elf=True)`` -- one design, two compile paths.
    """

    @iron.jit(N=_N, add_value=9)
    def add_nine(
        input_buf: In,
        output_buf: Out,
        *,
        N: CompileTime[int],
        add_value: CompileTime[int],
    ):
        return _add_const_design(input_buf, output_buf, N=N, add_value=add_value)

    out_xclbin = iron.zeros(_N, dtype=np.int32, device="npu")
    add_nine(input_array, out_xclbin)
    out_xclbin.to("cpu")

    out_elf = iron.zeros(_N, dtype=np.int32, device="npu")
    add_nine.specialize(full_elf=True)(input_array, out_elf)
    out_elf.to("cpu")

    np.testing.assert_array_equal(out_elf.numpy(), out_xclbin.numpy())


@iron.jit(full_elf=True)
def add_const_full_elf_trace(
    input_buf: In,
    output_buf: Out,
    *,
    N: CompileTime[int],
    add_value: CompileTime[int],
    trace_config: CompileTime[TraceConfig | None] = None,
    runtime_name: CompileTime[str | None] = None,
):
    tile_ty = np.ndarray[(_TILE_SIZE,), np.dtype[np.int32]]
    tensor_ty = np.ndarray[(N,), np.dtype[np.int32]]

    of_in = ObjectFifo(tile_ty, name="in")
    of_out = ObjectFifo(tile_ty, name="out")

    def core_body(of_in, of_out):
        for _ in range_(N // _TILE_SIZE):
            elem_in = of_in.acquire(1)
            elem_out = of_out.acquire(1)
            for i in range_(_TILE_SIZE):
                elem_out[i] = elem_in[i] + add_value
            of_in.release(1)
            of_out.release(1)

    worker = Worker(core_body, fn_args=[of_in.cons(), of_out.prod()])

    def sequence(a, b, in_h, out_h):
        in_h.fill(a)
        out_h.drain(b, wait=True)

    rt = Runtime(
        sequence,
        [tensor_ty, tensor_ty, of_in.prod(), of_out.cons()],
        name=runtime_name,
    )
    prog = Program(iron.get_current_device(), rt, workers=[worker])
    if trace_config:
        prog.enable_trace(trace_config.trace_size, workers=[worker])
    return prog.resolve_program()


@pytest.mark.parametrize("trace_size", [8192])
def test_full_elf_trace(trace_size):
    """Tracing works on the full-ELF path: output correct + trace collected."""
    ref = np.arange(_N, dtype=np.int32)
    a = tensor(ref, dtype=np.int32)
    c = tensor(np.zeros(_N, dtype=np.int32), dtype=np.int32)

    trace_config = TraceConfig(trace_size=trace_size)
    add_const_full_elf_trace(a, c, N=_N, add_value=0, trace_config=trace_config)

    c.to("cpu")
    np.testing.assert_array_equal(c.numpy(), ref)

    assert os.path.exists(trace_config.trace_file)
    assert trace_config.physical_mlir_path is not None
    assert os.path.exists(trace_config.physical_mlir_path)

    with open(trace_config.physical_mlir_path, "r") as f:
        physical_mlir_str = f.read()
    trace_buffer = trace_config.read_trace()
    trace_events = parse_trace(trace_buffer, physical_mlir_str)
    assert len(trace_events) > 0


def test_reused_trace_config_follows_each_compile(tmp_path):
    """A TraceConfig reused by a full-ELF design and then an xclbin one decodes
    each against the kernel that design dispatched."""
    ref = np.arange(_N, dtype=np.int32)
    trace_config = TraceConfig(trace_size=8192)
    for full_elf, runtime_name, kernel in (
        (True, "traced", "main:traced"),
        (False, None, DEFAULT_KERNEL),
    ):
        a = tensor(ref, dtype=np.int32)
        c = tensor(np.zeros(_N, dtype=np.int32), dtype=np.int32)
        add_const_full_elf_trace.specialize(full_elf=full_elf)(
            a,
            c,
            N=_N,
            add_value=4,
            trace_config=trace_config,
            runtime_name=runtime_name,
        )
        c.to("cpu")
        np.testing.assert_array_equal(c.numpy(), ref + 4)
        assert trace_config.kernel == kernel
        assert trace_config.trace_to_json(
            trace_config.physical_mlir_path, str(tmp_path / f"{kernel}.json")
        )


Chunk = np.ndarray[(4,), np.dtype[np.int32]]
Whole = np.ndarray[(16,), np.dtype[np.int32]]


def add_configuration(name, value):
    """A configuration whose one core adds `value` to a 4-element chunk."""
    input_fifo = ObjectFifo(Chunk, name=f"{name}_in")
    output_fifo = ObjectFifo(Chunk, name=f"{name}_out")

    def core(input_handle, output_handle):
        input_element = input_handle.acquire(1)
        output_element = output_handle.acquire(1)
        for index in range_(4):
            output_element[index] = input_element[index] + value
        input_handle.release(1)
        output_handle.release(1)

    worker = Worker(core, [input_fifo.cons(), output_fifo.prod()])

    def sequence(data, input_handle, output_handle):
        input_handle.fill(data)
        output_handle.drain(data, wait=True)

    runtime = Runtime(
        sequence,
        [Chunk, input_fifo.prod(), output_fifo.cons()],
        name=f"{name}_sequence",
    )
    configuration = DeviceConfiguration(
        name, NPU2Col1(), workers=[worker], runtimes=[runtime]
    )
    return configuration, runtime


_generations = []


def reconfigure_add_module(load_pdi_to_ctrl_pkt: bool | None = None):
    """Two configurations, one adding 2 to the first chunk, one 3 to the next."""
    add_two, add_two_sequence = add_configuration("add_two", 2)
    add_three, add_three_sequence = add_configuration("add_three", 3)

    def coordinator(whole):
        with add_two.configure():
            add_two_sequence.call(whole.window(0, (4,)))
        with add_three.configure():
            add_three_sequence.call(whole.window(4, (4,)))

    entry = Runtime(coordinator, [Whole])
    main = DeviceConfiguration("main", NPU2Col1(), runtimes=[entry])
    return Program.compose(
        [main, add_two, add_three],
        entry=entry,
        load_pdi_to_ctrl_pkt=load_pdi_to_ctrl_pkt,
    ).resolve_program()


def reconfigure_add_program(data: InOut):
    _generations.append(data)
    return reconfigure_add_module()


def reconfigure_add_by_ctrl_pkt_program(data: InOut):
    return reconfigure_add_module(load_pdi_to_ctrl_pkt=True)


reconfigure_add = iron.jit(reconfigure_add_program)
reconfigure_add_by_ctrl_pkt = iron.jit(reconfigure_add_by_ctrl_pkt_program)


def test_composed_program_compiles_to_full_elf_once():
    """Several device configurations need a full ELF, so the design becomes one
    without asking, and a second call reuses the kernel the first built."""
    expected = np.arange(16, dtype=np.int32)
    expected[0:4] += 2
    expected[4:8] += 3
    kernels = []
    for _ in range(2):
        data = iron.arange(16, dtype=np.int32, device="npu")
        reconfigure_add(data)
        data.to("cpu")
        np.testing.assert_array_equal(data.numpy(), expected)
        kernels.append(list(reconfigure_add._kernel_cache.values()))
    assert len(kernels[1]) == 1 and kernels[1][0] is kernels[0][0]
    assert kernels[0][0].elf_path is not None


def test_composed_program_loads_its_configurations_as_control_packets():
    """With load_pdi_to_ctrl_pkt, each configuration is loaded as control
    packets a DMA streams, and the result is the reload's."""
    expected = np.arange(16, dtype=np.int32)
    expected[0:4] += 2
    expected[4:8] += 3
    data = iron.arange(16, dtype=np.int32, device="npu")
    reconfigure_add_by_ctrl_pkt(data)
    data.to("cpu")
    np.testing.assert_array_equal(data.numpy(), expected)


def test_composed_program_served_from_cache_without_generating():
    """A design that learned it needs a full ELF keeps that in its cache entry,
    so a fresh design object finds the ELF without running the generator."""
    CompilableDesign(reconfigure_add_program).compile()
    generations = len(_generations)
    design = CompilableDesign(reconfigure_add_program)
    elf_path, insts = design.compile()
    assert len(_generations) == generations
    assert insts is None and elf_path.stat().st_size > 0
    assert design.full_elf is True
    assert design._full_elf_kernel_name == "main:sequence"


def test_composed_program_takes_full_elf_path(tmp_path):
    elf_path = tmp_path / "design.elf"
    design = reconfigure_add.compilable.specialize()
    assert design.compile(full_elf_path=elf_path) == (elf_path, None)
    assert elf_path.stat().st_size > 0
    with pytest.raises(ValueError, match="requires full-ELF compilation"):
        design.compile(
            xclbin_path=tmp_path / "design.xclbin", inst_path=tmp_path / "insts.bin"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
