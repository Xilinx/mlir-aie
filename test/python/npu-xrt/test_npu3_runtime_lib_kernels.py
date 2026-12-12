# test_npu3_runtime_lib_kernels.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# RUN: %run_on_npu3% %pytest %s
# REQUIRES: ryzen_ai_npu3, peano_aie4, aiebu_aie4, xrt_python_bindings

"""IRON library kernels that lean on aie_runtime_lib/AIE4, on npu3.

``bf16_exp`` takes ``EXP_BF16_CLAMP`` from the AIE4 ``lut_based_ops.h``, and
``rgba2hue`` gathers its reciprocals through ``aie::lut<4>`` from tables laid
out in AIE4's 32-entry runs, as does ``conv2dk1_i8`` its int8 activation
table (``common/table_i8.h``). Softmax, GELU, tanh and SiLU take AIE4's exp2
and tanh instructions, which their defaults use. rgba2hue and filter2d round
their shifts down, also after a kernel that leaves the core rounding to
nearest even, and put the caller's modes back. ``mm``'s integer builds take
AIE2P's tiles. Each runs through ``@iron.jit`` on ``NPU3Col1`` and is checked
against numpy under the error measured on npu3.
"""

import dataclasses
import math

import aie.iron as iron
import numpy as np
import pytest
from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, Worker, kernels
from aie.iron.algorithms.kernel_design import KernelDesign, shape_dtype
from aie.iron.buffer import Buffer
from aie.iron.controlflow import range_
from aie.iron.device import NPU3Col1, Tile
from aie.iron.kernel import ExternalFunction
from aie.utils.hostruntime import set_current_device
from ml_dtypes import bfloat16


@iron.jit
def _tiles(
    x: In,
    y: Out,
    *,
    kernel: CompileTime[ExternalFunction],
    tiles: CompileTime[int],
    count: CompileTime[int | None],
    setup: CompileTime[ExternalFunction | None] = None,
    probe: CompileTime[ExternalFunction | None] = None,
):
    """``kernel(x_tile, y_tile[, count])`` over ``tiles`` tiles on one core,
    after ``setup()`` if given, each call followed by ``probe(y_tile)`` if
    given."""
    in_ty, out_ty = kernel.arg_types()[:2]
    (n_in,), in_dt = shape_dtype(in_ty)
    (n_out,), out_dt = shape_dtype(out_ty)
    of_x = ObjectFifo(in_ty, name="x")
    of_y = ObjectFifo(out_ty, name="y")
    extra = [f for f in (setup, probe) if f is not None]

    def body(xs, ys, k, *fns):
        if setup is not None:
            fns[0]()
        for _ in range_(tiles):
            a, b = xs.acquire(1), ys.acquire(1)
            if count is None:
                k(a, b)
            else:
                k(a, b, count)
            if probe is not None:
                fns[-1](b)
            xs.release(1)
            ys.release(1)

    worker = Worker(
        body,
        [of_x.cons(), of_y.prod(), kernel, *extra],
        tile=Tile(0, 2),
    )

    def sequence(X, Y, xh, yh):
        xh.fill(X)
        yh.drain(Y, wait=True)

    rt = Runtime(
        sequence,
        [
            np.ndarray[(tiles * n_in,), np.dtype[in_dt]],
            np.ndarray[(tiles * n_out,), np.dtype[out_dt]],
            of_x.prod(),
            of_y.cons(),
        ],
    )
    return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()


def _run(fn, x, count=None, setup=None, probe=None):
    """Run ``fn`` over ``x`` in whole tiles; return the output."""
    (n_in,), in_dt = shape_dtype(fn.arg_types()[0])
    (n_out,), out_dt = shape_dtype(fn.arg_types()[1])
    tiles = len(x) // n_in
    xt = iron.tensor(np.asarray(x), dtype=in_dt, device="npu")
    yt = iron.zeros(tiles * n_out, dtype=out_dt, device="npu")
    _tiles(xt, yt, kernel=fn, tiles=tiles, count=count, setup=setup, probe=probe)
    yt.to("cpu")
    return yt.numpy().copy()


@pytest.fixture(autouse=True)
def npu3_col1():
    with set_current_device(NPU3Col1()):
        yield


def _every_finite_bf16(tile):
    """Every finite bf16 value, zero-padded to whole tiles."""
    v = np.arange(1 << 16, dtype=np.uint16).view(bfloat16)
    v = v[np.isfinite(v.astype(np.float32))]
    return np.concatenate([v, np.zeros(-len(v) % tile, bfloat16)])


def _gelu(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def test_bf16_exp_rounds_every_finite_input_correctly():
    # Measured on npu3: every finite bf16 input correctly rounded, subnormal
    # results included (npu2's contract allows 0.5% relative).
    fn = kernels.bf16_exp()
    x = _every_finite_bf16(1024)
    got = _run(fn, x)
    want = np.exp(np.clip(x.astype(np.float64), -88, 88)).astype(bfloat16)
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))


# The default builds, on AIE4's exp2 and tanh instructions: (true function,
# rtol, atol) for |got - f(x)| <= atol + rtol * |f(x)| over every finite bf16
# input. Largest errors measured on npu3: tanh 0.0379 absolute (0.082
# relative) at x = 0.5, where vtanh still returns x, which needs rtol 0.0735
# once atol 2^-8 is allowed; gelu 0.0143 absolute; silu 0.0208 absolute.
_VTANH_FAMILY = {
    "tanh": (np.tanh, 0.08, 2.0**-8),
    "gelu": (_gelu, 0.0, 2.0**-6),
    "silu": (lambda x: x / (1 + np.exp(-x)), 2.0**-8, 0.02),
}


@pytest.mark.parametrize("name", list(_VTANH_FAMILY))
def test_vtanh_family_over_every_finite_input(name):
    true_fn, rtol, atol = _VTANH_FAMILY[name]
    x = _every_finite_bf16(1024)
    got = _run(getattr(kernels, name)(tile_size=1024), x, 1024)
    with np.errstate(over="ignore"):
        want = true_fn(x.astype(np.float64))
    np.testing.assert_allclose(got.astype(np.float64), want, rtol=rtol, atol=atol)


def test_softmax():
    tile = 1024
    rng = np.random.default_rng(0)
    rows = 16
    scale = np.repeat([0.25, 1.0, 4.0, 16.0], rows // 4)[:, None]
    x = (rng.standard_normal((rows, tile)) * scale).astype(bfloat16)
    got = _run(kernels.softmax(tile_size=tile), x.reshape(-1), tile)
    x64 = x.astype(np.float64)
    z = np.exp(x64 - x64.max(axis=1, keepdims=True))
    want = z / z.sum(axis=1, keepdims=True)
    # Measured on npu3: 0.0027 absolute; once atol 1e-4 is allowed, the rest
    # needs rtol 0.0071.
    np.testing.assert_allclose(
        got.astype(np.float64).reshape(rows, tile), want, rtol=0.008, atol=1e-4
    )


def _leave_modes(saturation):
    """A kernel that leaves the core rounding to nearest even, and in
    ``saturation``, for the next kernel."""
    return ExternalFunction(
        f"leave_modes_{saturation}",
        source_string=f"""#include <aie_api/aie.hpp>
extern "C" void leave_modes_{saturation}() {{
  aie::set_saturation(aie::saturation_mode::{saturation});
  aie::set_rounding(aie::rounding_mode::conv_even);
}}""",
        arg_types=[],
    )


# What _modes_probe writes over a tile's first bytes: the core's rounding and
# saturation modes, then the codes of conv_even, saturate and none.
_PROBED = 5


def _modes_probe(tile_ty):
    """A kernel that writes the core's modes over the start of a uint8 tile."""
    return ExternalFunction(
        "modes_probe",
        source_string="""#include <aie_api/aie.hpp>
#include <stdint.h>
extern "C" void modes_probe(uint8_t *out) {
  out[0] = (uint8_t)aie::get_rounding();
  out[1] = (uint8_t)aie::get_saturation();
  out[2] = (uint8_t)aie::rounding_mode::conv_even;
  out[3] = (uint8_t)aie::saturation_mode::saturate;
  out[4] = (uint8_t)aie::saturation_mode::none;
}""",
        arg_types=[tile_ty],
    )


def _modes(probed):
    """``(rounding, saturation)`` as named by what ``_modes_probe`` wrote."""
    rnd, sat, conv_even, saturate, none = (int(v) for v in probed[:_PROBED])
    names = {saturate: "saturate", none: "none"}
    return ("conv_even" if rnd == conv_even else f"code {rnd}"), names.get(
        sat, f"code {sat}"
    )


@pytest.mark.parametrize("modes_left", [False, True], ids=["entry", "modes_left"])
def test_rgba2hue_reads_its_reciprocal_table(modes_left):
    width = 256
    rng = np.random.default_rng(1)
    lines = 64
    px = rng.integers(0, 256, size=(lines * width, 4), dtype=np.uint8)
    # Every max - min spread, the reciprocal table's index, in every channel
    # order, over the first half of the pixels.
    half = len(px) // 2
    spread = np.arange(half) % 256
    low = rng.integers(0, 256 - spread)
    mid = low + rng.integers(0, spread + 1)
    orders = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    for i in range(half):
        hi_c, mid_c, lo_c = orders[(i // 256) % 6]
        px[i, hi_c], px[i, mid_c], px[i, lo_c] = low[i] + spread[i], mid[i], low[i]
    # Red at the top with blue over green: a negative hue, which wraps
    # (235 here) whatever saturation the core was left in.
    px[-1, :3] = (255, 0, 128)
    x = px.reshape(-1)
    fn = kernels.rgba2hue(line_width=width)
    want = kernels.rgba2hue_ref(x)
    assert want[-1] == 235
    if not modes_left:
        np.testing.assert_array_equal(_run(fn, x, width), want)
        return
    # After each call a probe overwrites the tile's first bytes with the modes
    # rgba2hue left: the ones it found.
    probe = _modes_probe(fn.arg_types()[1])
    got = _run(fn, x, width, _leave_modes("saturate"), probe).reshape(lines, width)
    for row in got:
        assert _modes(row) == ("conv_even", "saturate")
    want = want.reshape(lines, width)
    np.testing.assert_array_equal(got[:, _PROBED:], want[:, _PROBED:])


@pytest.mark.parametrize("taps", ["random", "centre"])
def test_filter2d_rounds_its_shift_down(taps):
    width = 256
    fn = kernels.filter2d(line_width=width)
    # Left rounding to nearest even first, so rounding down is the kernel's
    # own doing.
    fn.contract = dataclasses.replace(fn.contract, setup=kernels.conv_even)
    design = KernelDesign(fn, calls=4)
    lines = design.sample_inputs(np.random.default_rng(3))
    if taps == "centre":
        # A centre tap of 1 over pixels of 9: 9 >> 4 is 0, where rounding to
        # nearest would give 1.
        kernel = np.zeros((3, 3), np.int16)
        kernel[1, 1] = 256
        lines = [np.full_like(a, 9) for a in lines[:3]] + [kernel]
    got = design.run(lines)
    verdict = design.check(got, lines)
    assert verdict, verdict.detail


@iron.jit
def _filter2d_then_probe(
    lines: In,
    out: Out,
    *,
    kernel: CompileTime[ExternalFunction],
    taps: CompileTime[tuple],
    setup: CompileTime[ExternalFunction],
    probe: CompileTime[ExternalFunction],
):
    """``setup()``, one filter2d call over three lines, then ``probe(out)``."""
    line_ty, taps_ty = kernel.arg_types()[0], kernel.arg_types()[5]
    (width,), _ = shape_dtype(line_ty)
    of_l = ObjectFifo(line_ty, name="lines", depth=3)
    of_o = ObjectFifo(line_ty, name="out", depth=1)
    weights = Buffer(
        taps_ty, name="taps", initial_value=np.array(taps, np.int16).reshape(3, 3)
    )

    def body(ls, outs, k, w, set_up, look):
        set_up()
        lin, o = ls.acquire(3), outs.acquire(1)
        k(lin[0], lin[1], lin[2], o, width, w)
        look(o)
        ls.release(3)
        outs.release(1)

    worker = Worker(
        body,
        [of_l.cons(), of_o.prod(), kernel, weights, setup, probe],
        tile=Tile(0, 2),
    )

    def sequence(L, O, lh, oh):
        lh.fill(L)
        oh.drain(O, wait=True)

    rt = Runtime(
        sequence,
        [
            np.ndarray[(3 * width,), np.dtype[np.uint8]],
            np.ndarray[(width,), np.dtype[np.uint8]],
            of_l.prod(),
            of_o.cons(),
        ],
    )
    return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()


def test_filter2d_puts_the_callers_modes_back():
    # Left rounding to nearest even and not saturating, where filter2d rounds
    # down and saturates: a centre tap of 1 over pixels of 9 gives 0, and the
    # probe after the call reads the modes filter2d found.
    width = 256
    fn = kernels.filter2d(line_width=width)
    lines = iron.tensor(np.full(3 * width, 9, np.uint8), dtype=np.uint8, device="npu")
    out = iron.zeros(width, dtype=np.uint8, device="npu")
    _filter2d_then_probe(
        lines,
        out,
        kernel=fn,
        taps=(0, 0, 0, 0, 256, 0, 0, 0, 0),
        setup=_leave_modes("none"),
        probe=_modes_probe(fn.arg_types()[3]),
    )
    out.to("cpu")
    got = out.numpy().copy()
    assert _modes(got) == ("conv_even", "none")
    assert not got[_PROBED:].any()


@pytest.mark.parametrize("output_channels", [64, 8])
def test_conv2dk1_i8_maps_through_every_table_entry(output_channels):
    # A permutation table, so each output names the entry it read, and
    # full-range data whose results reach all 256 entries: every one of
    # AIE4's 32-entry runs. With 8 output channels the 320-byte map ends in a
    # tail 256 bytes in. Exact against the contract's reference, as on npu2.
    width, channels, shift = 40, 64, 9
    fn = kernels.conv2dk1_i8(
        input_width=width, output_channels=output_channels, bias=True, table=True
    )
    design = KernelDesign(
        fn,
        calls=256 // output_channels,
        scalars=(width, channels, output_channels, shift),
    )
    rng = np.random.default_rng(2)
    x, w, b, _ = design.sample_inputs(rng)
    table = rng.permutation(256).astype(np.uint8).view(np.int8)
    inputs = [
        rng.integers(-128, 128, x.shape).astype(np.int8),
        rng.integers(-128, 128, w.shape).astype(np.int8),
        rng.integers(-(2**12), 2**12, b.shape).astype(np.int32),
        table,
    ]
    want = fn.expected(inputs, scalars=design.scalars)
    entries = np.argsort(table.view(np.uint8))[want.view(np.uint8)]
    assert len(np.unique(entries)) == 256
    got = design.run(inputs)
    verdict = design.check(got, inputs)
    assert verdict, verdict.detail


@pytest.mark.parametrize(
    "in_dt, out_dt",
    [
        (np.int8, np.int8),
        (np.int8, np.int16),
        (np.int8, np.int32),
        (np.int16, np.int16),
        (np.int16, np.int32),
    ],
    ids=["i8_i8", "i8_i16", "i8_i32", "i16_i16", "i16_i32"],
)
def test_mm_integer(in_dt, out_dt):
    # mm.cc builds mm_aie2p.h for AIE4: 8x8x8 int8 and 4x4x8 int16 tiles.
    fn = kernels.mm(input_dtype=in_dt, output_dtype=out_dt)
    design = KernelDesign(fn, calls=2)
    inputs = design.sample_inputs(np.random.default_rng(4))
    got = design.run(inputs)
    verdict = design.check(got, inputs)
    assert verdict, verdict.detail
