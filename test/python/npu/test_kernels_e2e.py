# test_kernels_e2e.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# lit runs this file in shards, from test_kernels_e2e_shard*.test: one lit test
# held the device for longer than lit's per-test timeout.

"""Device tests for the IRON kernel library, driven by ``kernel_cases.CASES``.

``test/python/test_kernel_contracts.py`` proves every contract matches its
factory and lowers to MLIR on the host. This file is the tier that needs a
device: each case runs through ``aie.iron.algorithms.kernel_design`` and is judged
under the tolerance its kernel declares. It catches what types cannot -- a
wrong exported symbol, a wrong compile flag, a DMA-alignment bug, a
reference that disagrees with the C++.

Two tiers share one table (``kernel_cases.py``):

* ``test_kernel`` runs the ``smoke`` cases on random data: one representative
  shape per kernel, on every pull request, then runs it again on new data
  on the design already loaded.
* ``test_kernel_extensive`` (marker ``extensive``, deselected by the lit
  shards) runs every case under every edge-data case its contract
  admits, for ``--seeds`` random seeds.
* ``kernel_check`` marks dedicated tests for factories the generic harness
  cannot check. They run in both tiers; their JUnit properties credit each
  named factory in the nightly catalogue without claiming timing coverage.

A pass says the kernel is within tolerance, not how close it is.
``--report-error PATH`` records, for every run of either tier, pass or fail,
its error against the contract's reference run on float64 inputs
(``cases.error_report``): ulps, results not correctly rounded, max abs/rel.

Cases whose kernels exist only for one NPU generation carry
``supported_devices`` (see ``conftest.py``), so they skip elsewhere.
"""

import pathlib

import aie.iron as iron
import numpy as np
import pytest
from aie.iron import (
    CascadeFlow,
    CompileTime,
    In,
    InOut,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    Worker,
    kernels,
)
from aie.iron.algorithms import kernel_design as kd
from aie.iron.buffer import Buffer
from aie.iron.device import Tile
from aie.iron.kernels import Param
from aie.utils.verify import compare, poisoned
from cases import error_report, inputs_for
from kernel_cases import CASES
from ml_dtypes import bfloat16


def _marks(case):
    """The case's device restriction, and a skip where the bound device refuses it."""
    marks = [pytest.mark.supported_devices(*case.devices)] if case.devices else []
    if case.refused:
        marks.append(pytest.mark.skip(reason=case.refused))
    return marks


def _param(case):
    return pytest.param(case, marks=_marks(case), id=case.name)


def _run_case(case, data_case: str, seed: int, report_error=None, params_of=None):
    design = case.kernel_design(guard=True)
    fn = design.fn
    inputs = inputs_for(
        case, data_case, np.random.default_rng(1000 + seed), design=design
    )
    if params_of is not None:
        # A tensor Param is compiled into the design: keep it to keep the design.
        inputs = [
            kept if fn.contract.roles[i] is Param else new
            for new, kept, i in zip(inputs, params_of, design._tensor_positions)
        ]
    # The output is poisoned so a kernel that writes nothing cannot pass.
    got = design.run(inputs)
    verdict = design.check(got, inputs)
    if report_error:
        entries = error_report(fn, got, inputs, calls=case.calls, scalars=case.scalars)
        report_error(f"{case.name}/{data_case}/s{seed}", entries, bool(verdict))
    assert verdict, f"{case.name} [{data_case}, seed {seed}]: {verdict.detail}"
    return inputs


@pytest.mark.parametrize("case", [_param(c) for c in CASES if c.smoke])
def test_kernel(case, report_error):
    first = _run_case(case, "random", 0, report_error)
    # New streamed data on the design the first run loaded: no call may read
    # what an earlier run left in core memory.
    _run_case(case, "random", 1, report_error, params_of=first)


def pytest_generate_tests(metafunc):
    if {"case", "data_case", "seed"} <= set(metafunc.fixturenames):
        seeds = metafunc.config.getoption("--seeds")
        params = [
            pytest.param(
                c,
                dc,
                seed,
                marks=_marks(c),
                id=f"{c.name}/{dc}/s{seed}",
            )
            for c in CASES
            for dc in (("random",) if c.refused else c.data_policy())
            for seed in range(seeds if dc == "random" else 1)
        ]
        metafunc.parametrize("case,data_case,seed", params)


@pytest.mark.extensive
def test_kernel_extensive(case, data_case, seed, report_error):
    _run_case(case, data_case, seed, report_error)


def test_case_names_are_unique():
    names = [c.name for c in CASES]
    assert len(names) == len(set(names)), "two cases share a series name"


# getExpBf16 reaches its tables through a Q8 fixed-point int16, so an input
# outside (-128, 128) used to wrap and fetch an unrelated entry. The two tests
# below pin the clamp that closes that (EXP_BF16_CLAMP in
# aie_runtime_lib/AIE2{,P}/lut_based_ops.h); the data-case sweep never reaches
# far enough past the wrap to catch a regression on its own.


def test_bf16_exp_saturates_outside_lut_domain():
    """Exp saturates rather than wrapping, over the whole real line."""
    fn = kernels.bf16_exp()
    xs = np.array(
        [88, 89, 128, 200, 4e4, np.inf, -88, -128, -200, -4e4, -np.inf],
        dtype=np.float32,
    )
    tile = np.zeros(1024, dtype=np.float32)
    tile[: len(xs)] = xs
    tile_bf16 = tile.astype(bfloat16)

    design = kd.KernelDesign(fn)
    got = design.run([tile_bf16.reshape(1, 1024)])
    expected = fn.expected([tile_bf16.reshape(1, 1024)])
    verdict = fn.judge(got, expected, calls=1)
    assert verdict, verdict.detail
    # Padding must not dilute the mismatch budget for the boundary inputs.
    verdict = compare(
        got[: len(xs)], expected.ravel()[: len(xs)], fn.contract_for().tolerance
    )
    assert verdict, verdict.detail


@pytest.mark.supported_devices("npu2")
def test_bf16_exp_full_clamped_range():
    """Check every lane relatively, including the nonzero subnormal tail."""
    fn = kernels.bf16_exp()
    tile = np.linspace(-88, 88, 1024, dtype=np.float32)
    # Include bf16 neighbors of both ends, the normal/subnormal transition,
    # infinities, and inputs that wrapped the old AIE2 Q8 lookup.
    edges = [
        -np.inf,
        -4e4,
        -200,
        -128,
        -89,
        -88,
        -87.5,
        -87,
        -1,
        -0.5,
        0,
        0.5,
        1,
        87,
        87.5,
        88,
        89,
        128,
        200,
        4e4,
        np.inf,
    ]
    tile[: len(edges)] = edges
    tile_bf16 = tile.astype(bfloat16).reshape(1, 1024)
    design = kd.KernelDesign(fn)
    got = design.run([tile_bf16])
    expected = fn.expected([tile_bf16])
    verdict = fn.judge(got, expected, calls=1)
    assert verdict, verdict.detail
    # No absolute floor or mismatch budget: zero at -88 and a single bad
    # exponent are failures, regardless of the other 1023 lanes.
    np.testing.assert_allclose(
        got.astype(np.float64),
        expected.ravel().astype(np.float64),
        rtol=0.01,
        atol=0,
    )


def test_softmax_wide_dynamic_range():
    """A tile whose x - max runs past the LUT domain still normalizes.

    Softmax subtracts the per-tile max, so its exp input is <= 0 but not
    bounded below. Before the clamp, Q8 wrapped those deeply-negative values
    onto a large positive entry, which swamped the normalizing sum and made
    every element of the tile wrong -- including the peak.
    """
    fn = kernels.softmax()
    tile = np.full(1024, -1000.0, dtype=np.float32)
    tile[0], tile[1] = 0.0, -5.0
    tile_bf16 = tile.astype(bfloat16)

    design = kd.KernelDesign(fn)
    got = design.run([tile_bf16.reshape(1, 1024)])
    verdict = fn.judge(got, fn.expected([tile_bf16.reshape(1, 1024)]), calls=1)
    assert verdict, verdict.detail
    # The peak must dominate: a wrapped index used to bury it at ~1e-14.
    assert got.astype(np.float32)[0] > 0.9


# AIE2's getTanhBf16 multiplied its flat end segments' slope of 0 by x, so
# +-inf gave NaN, and every kernel built on it followed: gelu's tanh argument,
# x * (c + d * x^2), overflows to inf from |x| = 2.13e13. Silu multiplied -inf
# by its sigmoid of 0, swiglu an overflowed x * w1 by a silu of 0, and the
# matmul epilogue's silu split an f32 x past bf16's range into inf and -inf.
_HUGE = np.array([8, 9, 1e4, 2e13, 2.2e13, 1e20, 1e30, 3e38, np.inf], np.float32)
_HUGE = np.concatenate([_HUGE, -_HUGE])


def _huge_tile(dtype, values=_HUGE):
    tile = np.zeros(1024, dtype=np.float32)
    tile[: len(values)] = values
    return tile.astype(dtype).reshape(1, 1024)


def _relu(x):
    return np.where(x > 0, x, 0)


def _step(x):
    return np.where(x > 0, 1, 0)


def _assert_gelu_saturates(got, tile):
    edge = tile.ravel()[: len(_HUGE)].astype(bfloat16).astype(np.float32)
    np.testing.assert_array_equal(got[: len(_HUGE)].astype(np.float32), _relu(edge))


# aie2 has only the LUT build, so use_lut=True is npu2's other one.
def _lut_on_npu2(*args):
    return pytest.param(
        *args, dict(use_lut=True), marks=pytest.mark.supported_devices("npu2")
    )


@pytest.mark.parametrize(
    "factory,limit,kwargs",
    [
        ("tanh", np.sign, {}),
        _lut_on_npu2("tanh", np.sign),
        ("sigmoid", _step, {}),
        _lut_on_npu2("sigmoid", _step),
        ("silu", _relu, {}),
        _lut_on_npu2("silu", _relu),
        ("gelu", _relu, {}),
    ],
    ids=lambda v: (
        ("lut" if v.get("use_lut") else "default") if isinstance(v, dict) else None
    ),
)
def test_activation_saturates_for_huge_inputs(factory, limit, kwargs):
    """Each activation takes its limit for large and infinite inputs."""
    fn = getattr(kernels, factory)(**kwargs)
    tile = _huge_tile(bfloat16)
    design = kd.KernelDesign(fn)
    got = design.run([tile])
    edge = tile.ravel()[: len(_HUGE)].astype(np.float32)
    np.testing.assert_array_equal(got[: len(_HUGE)].astype(np.float32), limit(edge))
    verdict = fn.judge(got, fn.expected([tile]), calls=1, inputs=[tile])
    assert verdict, verdict.detail


@pytest.mark.parametrize("kwargs", [{}, _lut_on_npu2()], ids=["default", "lut"])
def test_swiglu_zero_gate_hides_overflow(kwargs):
    """An x * w1 overflowing to inf, times a silu of exactly 0, gives 0, not NaN."""
    fn = kernels.swiglu(**kwargs)
    x = _huge_tile(bfloat16, [1e20, 1e20, 1e20, 2, 1, 1])
    w1 = _huge_tile(bfloat16, [1e20, 1e20, -1e20, np.inf, 1, 1])
    w2 = _huge_tile(bfloat16, [-1e20, 1e20, 1e20, -1e3, np.inf, -np.inf])
    design = kd.KernelDesign(fn)
    got = design.run([x, w1, w2])
    np.testing.assert_array_equal(
        got[:6].astype(np.float32), [0, np.inf, -np.inf, 0, np.inf, 0]
    )
    verdict = fn.judge(got, fn.expected([x, w1, w2]), calls=1)
    assert verdict, verdict.detail


def test_epilogue_gelu_saturates_for_huge_inputs():
    """The matmul epilogue's gelu, which narrows its f32 input to bf16 first."""
    fn = kernels.mm_activation_epilogue()
    tile = _huge_tile(np.float32)
    design = kd.KernelDesign(fn, scalars=(2,))
    got = design.run([tile])
    _assert_gelu_saturates(got, tile)
    verdict = design.check(got, [tile])
    assert verdict, verdict.detail


def test_epilogue_silu_saturates_for_huge_inputs():
    """The epilogue's silu keeps f32 inputs past bf16's range finite."""
    fn = kernels.mm_activation_epilogue()
    finite = np.concatenate([_HUGE[np.isfinite(_HUGE)], [3.4e38, -3.4e38]])
    tile = _huge_tile(np.float32, finite)
    design = kd.KernelDesign(fn, scalars=(1,))
    got = design.run([tile])
    np.testing.assert_allclose(got[: len(finite)], _relu(finite), rtol=2**-16)
    verdict = design.check(got, [tile])
    assert verdict, verdict.detail


@pytest.mark.parametrize("vectorized", [True, False], ids=["vector", "scalar"])
def test_argmax_of_a_tile_with_no_finite_value(vectorized):
    """A tile of -inf, or of NaN, resolves to its first element as -inf."""
    n = 1000
    tiles = np.stack([np.full(n, -np.inf), np.full(n, np.nan)]).astype(bfloat16)
    fn = kernels.argmax(tile_size=n, dtype=bfloat16, vectorized=vectorized)
    design = kd.KernelDesign(
        fn,
        calls=2,
        scalars=(7,),
    )
    got = design.run([tiles])
    records = got.reshape(2, 2)
    np.testing.assert_array_equal(records[:, 0].view(np.float32), [-np.inf, -np.inf])
    np.testing.assert_array_equal(records[:, 1], [7, 7])
    verdict = design.check(got, [tiles])
    assert verdict, verdict.detail


@pytest.mark.parametrize("vectorized", [True, False], ids=["vector", "scalar"])
def test_argmax_ties_minus_zero_with_plus_zero(vectorized):
    """-0 reads as +0, so the first zero wins whichever sign it has."""
    n = 72
    # (-0's index, +0's index): across lanes, within a lane, into the tail.
    zeros_at = [(33, 0), (1, 32), (1, 33), (2, 66)]
    tiles = np.full((len(zeros_at), n), -np.inf, np.float32)
    for tile, (minus, plus) in zip(tiles, zeros_at):
        tile[[minus, plus]] = [-0.0, 0.0]
    tiles = tiles.astype(bfloat16)
    calls = len(tiles)
    fn = kernels.argmax(tile_size=n, dtype=bfloat16, vectorized=vectorized)
    design = kd.KernelDesign(
        fn,
        calls=calls,
        scalars=(0,),
    )
    got = design.run([tiles])
    records = got.reshape(calls, 2)
    np.testing.assert_array_equal(records[:, 0], [0] * calls)
    np.testing.assert_array_equal(records[:, 1], [0, 1, 1, 2])
    verdict = design.check(got, [tiles])
    assert verdict, verdict.detail


def _bf16_from_bits(u):
    return (np.asarray(u, np.uint32) << 16).view(np.float32).astype(bfloat16)


def _bf16_product_ties(n, odd_below):
    """Return ``n`` bf16 pairs whose f32 product is an exact bf16 tie.

    Args:
        n: How many pairs.
        odd_below: Whether the tie's lower bf16 neighbour is odd, where
            conv_even rounds up, or even, where it rounds down.

    Returns:
        ``(x, y, below)``: the operands and, as bits, the lower neighbour.
    """
    rng = np.random.default_rng(0)
    xs, ys = [], []
    while len(xs) < n:
        a = _bf16_from_bits(rng.integers(0x3F00, 0x4000, 4096, dtype=np.uint32))
        b = _bf16_from_bits(rng.integers(0x3F00, 0x4000, 4096, dtype=np.uint32))
        p = (a.astype(np.float32) * b.astype(np.float32)).view(np.uint32)
        tie = ((p & 0xFFFF) == 0x8000) & (((p >> 16) & 1) == int(odd_below))
        xs.extend(a[tie].tolist())
        ys.extend(b[tie].tolist())
    x = np.asarray(xs[:n], bfloat16)
    y = np.asarray(ys[:n], bfloat16)
    return x, y, (x.astype(np.float32) * y.astype(np.float32)).view(np.uint32) >> 16


@pytest.mark.kernel_check("set_rounding", invalidates_timing=True)
def test_setup_reaches_the_core():
    """A contract's ``setup`` must change the core, not just declare an intent.

    A fresh core rounds ``floor``, so every contract judged against a numpy
    reference names ``conv_even`` as its ``setup``. Nothing else in the suite
    separates the two modes: ordinary data rounds the same way under both, so
    a ``setup`` that never ran would still pass. These inputs are exact ties
    -- their product falls precisely halfway between two bf16 values, with an
    odd lower neighbor -- which is the one case where floor and conv_even
    must disagree.
    """
    n = 1024
    x, y, bits = _bf16_product_ties(n, odd_below=True)
    floor_result = _bf16_from_bits(bits)
    conv_even_result = _bf16_from_bits(bits + 1)  # ties away from the odd neighbor

    fn = kernels.mul(tile_size=n)
    design = kd.KernelDesign(fn)
    got = design.run([x.reshape(1, n), y.reshape(1, n)])[:n].astype(bfloat16)

    assert np.array_equal(got, conv_even_result), (
        f"{int((got == floor_result).sum())} of {n} ties rounded floor: the "
        "contract's setup did not reach the core"
    )


_LEAK_TIES = 1024


@iron.jit
def _after_a_kernel_design(
    x: In, y: In, z: Out, *, first: CompileTime[str], kept: CompileTime[str]
):
    mul = kernels.mul(tile_size=_LEAK_TIES)
    x_ty, y_ty, z_ty = mul.arg_types()
    of_x = ObjectFifo(x_ty, name="x", depth=1)
    of_y = ObjectFifo(y_ty, name="y", depth=1)
    of_z = ObjectFifo(z_ty, name="z", depth=1)
    if first == "conv2dk1":
        conv = kernels.conv2dk1(input_channels=8, output_channels=8)
        act_ty, wts_ty, conv_out_ty = conv.arg_types()[:3]
        bufs = [
            Buffer(act_ty, name="act", initial_value=np.zeros(256, np.int8)),
            Buffer(wts_ty, name="wts", initial_value=np.zeros(64, np.int8)),
            Buffer(conv_out_ty, name="conv_out"),
        ]
        kernel, scalars = conv, (32, 8, 8, 1)
    elif first == "grid_decode":
        kernel = kernels.grid_decode(width=4, channels=8, obj_at=4, cls_at=5, classes=2)
        bufs = [
            Buffer(t, name=f"grid_{i}", initial_value=np.zeros(*kd.shape_dtype(t)))
            for i, t in enumerate(kernel.arg_types()[:2])
        ]
        scalars = (0, 8)
    else:
        fused = kernels.fused_mm(rounding="floor")
        kernel = fused.mm_fused_k_step
        bufs = [
            Buffer(t, name=f"k_step_{i}", initial_value=np.zeros(*kd.shape_dtype(t)))
            for i, t in enumerate(kernel.arg_types()[:3])
        ]
        scalars = (0,)

    def core(of_x, of_y, of_z, setup, kernel, mul, *bufs):
        setup()
        kernel(*bufs, *scalars)
        tx, ty, tz = of_x.acquire(1), of_y.acquire(1), of_z.acquire(1)
        mul(tx, ty, tz)
        of_x.release(1)
        of_y.release(1)
        of_z.release(1)

    worker = Worker(
        core,
        [of_x.cons(), of_y.cons(), of_z.prod()]
        + [kernels.set_rounding(kernels.RoundingMode(kept)), kernel, mul, *bufs],
    )

    def seq(host_x, host_y, host_z, x_in, y_in, z_out):
        x_in.fill(host_x)
        y_in.fill(host_y)
        z_out.drain(host_z, wait=True)

    rt = Runtime(seq, [x_ty, y_ty, z_ty, of_x.prod(), of_y.prod(), of_z.cons()])
    return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()


@pytest.mark.kernel_check(
    "conv2dk1", "fused_mm", "grid_decode", "mul", invalidates_timing=True
)
@pytest.mark.parametrize(
    "first, kept, odd_below",
    [
        # conv2dk1 has no AIE4 build.
        pytest.param(
            "conv2dk1",
            "conv_even",
            False,
            marks=pytest.mark.supported_devices("npu1", "npu2"),
        ),
        ("mm_fused_k_step", "conv_even", True),
        ("grid_decode", "floor", True),
    ],
)
def test_a_kernel_leaves_the_rounding_mode_as_it_found_it(first, kept, odd_below):
    """A kernel that needs its own rounding must put the core's back.

    The setup leaves ``kept`` for whatever runs next. conv2dk1 rounds
    positive_inf, which rounds a tie up where conv_even rounds it down (an
    even lower neighbour); a floor build of fused_mm's k step rounds down
    where conv_even rounds up (an odd one), and grid_decode's conv_even
    does the same against a floor core. mul run after each shows which mode
    it found.
    """
    x, y, below = _bf16_product_ties(_LEAK_TIES, odd_below=odd_below)
    want = below + int(kept == "conv_even" and odd_below)
    z = iron.zeros(_LEAK_TIES, dtype=bfloat16, device="npu")
    _after_a_kernel_design(
        iron.tensor(x, device="npu"),
        iron.tensor(y, device="npu"),
        z,
        first=first,
        kept=kept,
    )
    got = z.numpy().astype(bfloat16)
    assert np.array_equal(got, _bf16_from_bits(want)), (
        f"{int((got != _bf16_from_bits(want)).sum())} of {_LEAK_TIES} ties "
        f"rounded the other way: {first} left the core in its own rounding mode"
    )


@pytest.mark.kernel_check("grid_decode")
@pytest.mark.parametrize("stride", [8, 16, 32])
def test_grid_decode_keeps_a_tiny_exp_through_the_stride(stride):
    """exp(dw) * stride near float32's ends, every bf16 dw and dh there.

    Below ln(FLT_MIN) exp alone is subnormal, but times the stride it can be
    normal again (exp(-88) * 32 =~ 1.9e-37), so flushing exp to zero before
    the stride misses the contract's relative tolerance; near 88 the
    product overflows first. Random data almost never lands in either band.
    """
    fn = kernels.grid_decode()
    band = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16).view(bfloat16)
    band = band[np.isfinite(band.astype(np.float32))]
    band = band[(np.abs(band.astype(np.float32)) >= 80) & (np.abs(band) <= 105)]
    width, channels = 52, 144
    calls = -(-band.size // width)
    design = kd.KernelDesign(fn, calls=calls, scalars=(3, stride))
    inputs = design.sample_inputs(np.random.default_rng(stride))
    cells = inputs[0].reshape(calls, width, channels)
    flat = np.zeros(calls * width, bfloat16)
    flat[: band.size] = band
    cells[..., 2] = flat.reshape(calls, width)
    cells[..., 3] = flat[::-1].reshape(calls, width)
    got = design.run(inputs)
    verdict = design.check(got, inputs)
    assert verdict, verdict.detail


def _skips_first_vector():
    tile = np.ndarray[(64,), np.dtype[np.int32]]
    return iron.ExternalFunction(
        "skips_first_vector",
        source_string="""extern "C" {
void skips_first_vector(int *in, int *out) {
  for (int i = 16; i < 64; i++)
    out[i] = in[i];
}
}""",
        arg_types=[tile, tile],
        contract=kernels.KernelContract(roles=(In, Out), reference=lambda x: x),
    )


def test_guard_poisons_the_core_tile():
    """An output element the kernel never writes reads back as poison.

    Poisoning the host buffer alone is not enough: the DMA overwrites it with
    the core's tile, which held zeros, so a kernel that skipped a vector
    passed every data case whose reference was zero there.
    """
    calls = 3
    fn = _skips_first_vector()
    x = np.arange(calls * 64, dtype=np.int32).reshape(calls, 64) + 1
    design = kd.KernelDesign(fn, calls=calls, guard=True)
    got = design.run([x])
    got = got.reshape(calls, 64)
    np.testing.assert_array_equal(got[:, 16:], x[:, 16:])
    skipped = got[:, :16]
    assert (skipped == poisoned(1, np.int32)[0]).all(), (
        f"the elements the kernel skipped read back as {np.unique(skipped)}, "
        "not the poison"
    )


def test_run_refuses_a_kernel_that_writes_past_its_tile():
    tile = np.ndarray[(64,), np.dtype[np.int32]]
    fn = iron.ExternalFunction(
        "writes_past_its_tile",
        source_string="""extern "C" {
void writes_past_its_tile(int *in, int *out) {
  for (int i = 0; i < 68; i++)
    out[i] = in[i % 64];
}
}""",
        arg_types=[tile, tile],
        contract=kernels.KernelContract(roles=(In, Out), reference=lambda x: x),
    )
    x = np.arange(2 * 64, dtype=np.int32).reshape(2, 64) + 1
    with pytest.raises(RuntimeError, match=r"changed 32 guard byte\(s\)"):
        kd.KernelDesign(fn, calls=2, guard=True).run([x])


def _adds_param(vector_loads=False):
    # The scalar loop reads w wherever it sits; aie::load_v assumes a
    # 64-byte aligned w and rounds a misaligned address down.
    name = f"adds_param_{'vector' if vector_loads else 'scalar'}"
    body = (
        "aie::store_v(out + i, aie::add(aie::load_v<16>(in + i), "
        "aie::load_v<16>(w + i)));"
        if vector_loads
        else "for (int j = i; j < i + 16; j++) out[j] = in[j] + w[j];"
    )
    tile = np.ndarray[(64,), np.dtype[np.int32]]
    return iron.ExternalFunction(
        name,
        source_string=f"""#include <aie_api/aie.hpp>
extern "C" void {name}(int *in, int *w, int *out) {{
  for (int i = 0; i < 64; i += 16) {{
    {body}
  }}
}}""",
        arg_types=[tile, tile, tile],
        contract=kernels.KernelContract(
            roles=(In, kernels.Param, Out), reference=lambda x, w: x + w
        ),
    )


def _run_adds_param(vector_loads, offset):
    calls = 2
    fn = _adds_param(vector_loads)
    x = np.arange(calls * 64, dtype=np.int32).reshape(calls, 64)
    w = np.arange(64, dtype=np.int32) * 1000 + 7
    design = kd.KernelDesign(fn, calls=calls, arg_byte_offsets=((1, offset),))
    got = design.run([x, w])
    return got.reshape(calls, 64), x + w


@pytest.mark.parametrize("offset", [4, 16])
def test_a_param_at_a_byte_offset_is_read_there(offset):
    got, ref = _run_adds_param(False, offset)
    np.testing.assert_array_equal(got, ref)


@pytest.mark.supported_devices("npu2")
def test_a_vector_load_from_a_param_at_a_byte_offset_is_caught():
    """The misaligned-weights bug: 16 bytes past a 64-byte boundary, load_v reads the wrong words.

    mobilenet packs several layers' weights into one buffer, and a view 16
    bytes past alignment passed every aligned harness case.
    """
    got, ref = _run_adds_param(True, 0)
    np.testing.assert_array_equal(got, ref)
    got, ref = _run_adds_param(True, 16)
    assert (got != ref).any(), "a load_v from a misaligned param read it right"


# ---------------------------------------------------------------------------
# cascade_mm: a two-tile design. The PUT half streams A * B onto the cascade
# and the GET half adds its own product and the cascade term into C, so the
# generic one-Worker builder cannot run it; this test builds the chain by hand
# (PUT, then PUT_GET tiles, then GET) and judges it against the products.
# ---------------------------------------------------------------------------

_CASCADE_DTYPES = {
    "i16_i16": (np.int16, np.int16),
    "i16_i32": (np.int16, np.int32),
    "bf16_bf16": (bfloat16, bfloat16),
    "bf16_f32": (bfloat16, np.float32),
}
# Each tile runs its kernel twice on the same operands, so the GET half's
# second call must add into the C its first call wrote.
_CASCADE_CALLS = 2


@iron.jit
def _cascade_design(
    *tensors: InOut,
    combo: CompileTime[str],
    m: CompileTime[int],
    k: CompileTime[int],
    n: CompileTime[int],
    tiles: CompileTime[int],
):
    in_dt, out_dt = _CASCADE_DTYPES[combo]
    kw = dict(dim_m=m, dim_k=k, dim_n=n, input_dtype=in_dt, output_dtype=out_dt)
    get = kernels.cascade_mm(**kw)
    put = kernels.cascade_mm_put(**kw)
    zero = get.contract.initializers[0][1](get)
    a_ty, b_ty, c_ty = get.arg_types()
    # Single-buffered, so 64x64 with a 32-bit C fits in a core tile's memory.
    of_a = [ObjectFifo(a_ty, name=f"a{i}", depth=1) for i in range(tiles)]
    of_b = [ObjectFifo(b_ty, name=f"b{i}", depth=1) for i in range(tiles)]
    of_c = ObjectFifo(c_ty, name="c", depth=1)
    unused = np.zeros(m * n, dtype=np.dtype(out_dt))

    def put_core(of_a, of_b, scratch, k_put):
        a, b = of_a.acquire(1), of_b.acquire(1)
        for _ in range(_CASCADE_CALLS):
            k_put(a, b, scratch)
        of_a.release(1)
        of_b.release(1)

    def get_core(of_a, of_b, of_c, k_zero, k_get):
        a, b, c = of_a.acquire(1), of_b.acquire(1), of_c.acquire(1)
        k_zero(c)
        for _ in range(_CASCADE_CALLS):
            k_get(a, b, c)
        of_a.release(1)
        of_b.release(1)
        of_c.release(1)

    # The cascade runs north to south: tile i sits above tile i + 1.
    workers = []
    for i in range(tiles):
        ins = [of_a[i].cons(), of_b[i].cons()]
        if i == tiles - 1:
            fn, args = get_core, ins + [of_c.prod(), zero, get]
        else:
            scratch = Buffer(c_ty, name=f"scratch{i}", initial_value=unused)
            fn, args = put_core, ins + [scratch, put if i == 0 else get.put_get]
        workers.append(Worker(fn, args, tile=Tile(0, 1 + tiles - i)))
    for up, down in zip(workers, workers[1:]):
        CascadeFlow(up, down)

    def seq(*args):
        hosts, handles = args[: 2 * tiles + 1], args[2 * tiles + 1 :]
        for handle, host in zip(handles[:-1], hosts[:-1]):
            handle.fill(host)
        handles[-1].drain(hosts[-1], wait=True)

    producers = [f.prod() for pair in zip(of_a, of_b) for f in pair]
    rt = Runtime(seq, [a_ty, b_ty] * tiles + [c_ty] + producers + [of_c.cons()])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


def _cascade_device_marks(combo):
    # The bf16 chains have only been run on npu2; AIE4 has no cascade_mm.
    if combo.startswith("bf16"):
        return [pytest.mark.supported_devices("npu2")]
    return [pytest.mark.supported_devices("npu1", "npu2")]


def _cascade_cases():
    for combo in _CASCADE_DTYPES:
        for dim in (16, 32, 64):
            for tiles in (2, 3):
                smoke = (combo, dim, tiles) in (
                    ("i16_i16", 16, 2),
                    ("bf16_f32", 32, 3),
                )
                marks = [] if smoke else [pytest.mark.extensive]
                yield pytest.param(
                    combo,
                    (dim, dim, dim),
                    tiles,
                    False,
                    marks=marks + _cascade_device_marks(combo),
                    id=f"{combo}-{dim}-{tiles}",
                )
    extensive = [pytest.mark.extensive]
    for combo in _CASCADE_DTYPES:
        # 24 does not tile, so AIE2P falls back to the scalar kernel.
        yield pytest.param(
            combo,
            (24,) * 3,
            3,
            False,
            marks=extensive + _cascade_device_marks(combo),
            id=f"{combo}-24-3",
        )
    for combo in ("i16_i16", "i16_i32"):
        # K = 24 tiles, but in K steps of 8 rather than 16.
        marks = extensive + _cascade_device_marks(combo)
        yield pytest.param(
            combo, (16, 24, 16), 3, False, marks=marks, id=f"{combo}-16x24x16-3"
        )
        yield pytest.param(
            combo, (64,) * 3, 3, True, marks=marks, id=f"{combo}-64-3-full_range"
        )


@pytest.mark.kernel_check("cascade_mm", "cascade_mm_put")
@pytest.mark.parametrize("combo,shape,tiles,full_range", list(_cascade_cases()))
def test_cascade_mm_chain(combo, shape, tiles, full_range):
    in_dt, out_dt = _CASCADE_DTYPES[combo]
    m, k, n = shape
    get = kernels.cascade_mm(
        dim_m=m, dim_k=k, dim_n=n, input_dtype=in_dt, output_dtype=out_dt
    )
    rng = np.random.default_rng(3)
    sizes = [m * k, k * n] * tiles
    if in_dt is bfloat16:
        xs = [rng.standard_normal(s).astype(bfloat16) for s in sizes]
    else:
        # Full range overflows the output type: C wraps like the scalar kernel.
        limit = 32767 if full_range else get.input_limit(np.int16)
        xs = [rng.integers(-limit, limit, size=s).astype(np.int16) for s in sizes]
    tensors = [iron.tensor(x, dtype=in_dt, device="npu") for x in xs]
    c = iron.tensor(np.zeros(m * n, out_dt), dtype=out_dt, device="npu")
    _cascade_design(*tensors, c, combo=combo, m=m, k=k, n=n, tiles=tiles)
    got = c.numpy().copy()

    wide = np.float64 if in_dt is bfloat16 else np.int64
    a_s = [x.astype(wide).reshape(m, k) for x in xs[0::2]]
    b_s = [x.astype(wide).reshape(k, n) for x in xs[1::2]]
    exact = _CASCADE_CALLS * sum(a @ b for a, b in zip(a_s, b_s))
    if in_dt is not bfloat16:
        expected = exact.astype(out_dt).reshape(-1)
        bad = int((got != expected).sum())
        assert bad == 0, f"{bad} of {m * n} outputs differ"
        return
    # Every bf16 product is exact in fp32, so an fp32 sum of n terms, in any
    # order, is within n * 2**-24 * sum|a*b| of the exact result. A bf16 C is
    # rounded once a call, half a bf16 ulp each: 2**-8 of the final value
    # covers both roundings of two calls.
    terms = sum(abs(a) @ abs(b) for a, b in zip(a_s, b_s))
    n_terms = _CASCADE_CALLS * (tiles * k + 1)
    bound = n_terms * 2.0**-24 * _CASCADE_CALLS * terms
    if out_dt is bfloat16:
        bound = bound + 2.0**-8 * np.abs(exact)
    err = np.abs(got.astype(np.float64).reshape(m, n) - exact)
    assert (err <= bound).all(), (
        f"{int((err > bound).sum())} of {m * n} outputs outside the fp32 "
        f"summation bound; max |err| {err.max():.4g}"
    )


# ---------------------------------------------------------------------------
# mm's k_tail: each call zeroes one operand's tail (the other's goes to a
# scratch tile) and multiplies, so a tail the call leaves unzeroed (NaN, or
# the integer maximum) reaches C through the other operand's random tail.
# ---------------------------------------------------------------------------

_K_TAIL_CONFIGS = {
    "bf16_f32": dict(input_dtype=bfloat16, output_dtype=np.float32),
    "bf16_f32_b_col": dict(
        input_dtype=bfloat16, output_dtype=np.float32, b_col_maj=True
    ),
    "bf16_f32_emulated": dict(
        input_dtype=bfloat16,
        output_dtype=np.float32,
        emulate_bf16_mmul_with_bfp16=True,
    ),
    "bf16_f32_emulated_b_col": dict(
        input_dtype=bfloat16,
        output_dtype=np.float32,
        emulate_bf16_mmul_with_bfp16=True,
        b_col_maj=True,
    ),
    "i8_i32": dict(input_dtype=np.int8, output_dtype=np.int32),
    "i16_i32": dict(input_dtype=np.int16, output_dtype=np.int32),
    "i16_i32_b_col": dict(input_dtype=np.int16, output_dtype=np.int32, b_col_maj=True),
    "scalar_bf16_f32": dict(
        input_dtype=bfloat16, output_dtype=np.float32, vectorized=False
    ),
    "scalar_bf16_f32_b_col": dict(
        input_dtype=bfloat16, output_dtype=np.float32, vectorized=False, b_col_maj=True
    ),
    "scalar_i16_i32": dict(
        input_dtype=np.int16, output_dtype=np.int32, vectorized=False
    ),
}
_K_TAIL_DIM = 64
# Every boundary inside, at and past a micro-tile of K (1, 4 or 8 wide), and
# bounds outside the tile, which clamp to it.
_K_TAIL_VALID = (-9, -1, 0, 1, 3, 4, 5, 7, 8, 9, 33, 63, 64, 65)
_K_TAIL_CALLS = [(kv, side) for kv in _K_TAIL_VALID for side in "ab"]


@iron.jit
def _k_tail_design(a: In, b: In, c: Out, *, config: CompileTime[str]):
    fn = kernels.mm(_K_TAIL_DIM, _K_TAIL_DIM, _K_TAIL_DIM, **_K_TAIL_CONFIGS[config])
    a_ty, b_ty, c_ty = fn.arg_types()
    of_a = ObjectFifo(a_ty, name="a", depth=1)
    of_b = ObjectFifo(b_ty, name="b", depth=1)
    of_c = ObjectFifo(c_ty, name="c", depth=1)
    # Square, so one scratch tile stands in for either operand.
    scratch = Buffer(a_ty, name="scratch")

    def core(of_a, of_b, of_c, scratch, mm, zero, k_tail):
        for kv, side in _K_TAIL_CALLS:
            ta, tb, tc = of_a.acquire(1), of_b.acquire(1), of_c.acquire(1)
            zero(tc)
            if side == "a":
                k_tail(ta, scratch, kv)
            else:
                k_tail(scratch, tb, kv)
            mm(ta, tb, tc)
            of_a.release(1)
            of_b.release(1)
            of_c.release(1)

    worker = Worker(
        core,
        [of_a.cons(), of_b.cons(), of_c.prod(), scratch, fn, fn.zero, fn.k_tail],
    )

    def seq(host_a, host_b, host_c, a_in, b_in, c_out):
        a_in.fill(host_a)
        b_in.fill(host_b)
        c_out.drain(host_c, wait=True)

    calls = len(_K_TAIL_CALLS)
    hosts = [
        np.ndarray[(calls * kd.elems(t),), np.dtype[kd.shape_dtype(t)[1]]]
        for t in (a_ty, b_ty, c_ty)
    ]
    rt = Runtime(seq, hosts + [of_a.prod(), of_b.prod(), of_c.cons()])
    return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()


def _k_tail_cases():
    for config, kw in _K_TAIL_CONFIGS.items():
        # AIE2 has no bfp16 to emulate bf16 with.
        npu2 = kw.get("emulate_bf16_mmul_with_bfp16", False)
        marks = [pytest.mark.supported_devices("npu2")] if npu2 else []
        yield pytest.param(config, marks=marks, id=config)


@pytest.mark.kernel_check("mm")
@pytest.mark.parametrize("config", list(_k_tail_cases()))
def test_mm_k_tail_zeroes_each_operand_past_k_valid(config):
    fn = kernels.mm(_K_TAIL_DIM, _K_TAIL_DIM, _K_TAIL_DIM, **_K_TAIL_CONFIGS[config])
    in_dt = np.dtype(_K_TAIL_CONFIGS[config]["input_dtype"])
    out_dt = np.dtype(_K_TAIL_CONFIGS[config]["output_dtype"])
    calls = len(_K_TAIL_CALLS)
    a, b = kd.KernelDesign(fn, calls=calls).sample_inputs(np.random.default_rng(5))
    poison = np.iinfo(in_dt).max if in_dt.kind == "i" else np.nan
    for i, (kv, side) in enumerate(_K_TAIL_CALLS):
        clamped = min(max(kv, 0), _K_TAIL_DIM)
        if side == "a":
            a[i, :, clamped:] = poison
        else:
            b[i, clamped:] = poison
    a_dev = iron.tensor(fn.contract.layouts[0].encode(a).reshape(-1), dtype=in_dt)
    b_dev = iron.tensor(fn.contract.layouts[1].encode(b).reshape(-1), dtype=in_dt)
    c_dev = iron.tensor(
        np.zeros(calls * _K_TAIL_DIM * _K_TAIL_DIM, out_dt), dtype=out_dt
    )
    _k_tail_design(a_dev, b_dev, c_dev, config=config)
    got = c_dev.numpy().copy().reshape(calls, -1)

    wide = np.int64 if in_dt.kind == "i" else np.float64
    for i, (kv, side) in enumerate(_K_TAIL_CALLS):
        clamped = min(max(kv, 0), _K_TAIL_DIM)
        exact = a[i, :, :clamped].astype(wide) @ b[i, :clamped].astype(wide)
        verdict = fn.judge(got[i], exact.astype(out_dt)[None])
        assert verdict, f"k_valid {kv}, {side}'s tail: {verdict.detail}"


_LUT_PAIR_SRC = """#include <aie_api/aie.hpp>
#include <stdint.h>
__attribute__((section(".aie.bank1"), aligned(32))) int16 tbl_ab[512];
__attribute__((section(".aie.bank2"), aligned(32))) int16 tbl_cd[512];
extern "C" void lut_pair(uint8_t *out) {
  using lut_t = aie::lut<4, bfloat16, bfloat16>;
  lut_t l(256, (bfloat16 *)tbl_ab, (bfloat16 *)tbl_cd);
  aie::parallel_lookup<uint16, lut_t, aie::lut_oor_policy::truncate> lk(l, 0);
  aie::vector<int16, 16> idx = aie::load_v<16>((int16 *)out);
  *(v16bfloat16 *)out = lk.fetch(idx.cast_to<uint16>());
}
"""


def _lut_pair_object(tmp_path, aiecc_flags):
    """Compile a design whose kernel builds an aie::lut, returning its object."""
    from aie.iron import ExternalFunction
    from aie.utils.config import cxx_header_path

    src = tmp_path / f"lut_pair_{len(aiecc_flags)}.cc"
    src.write_text(_LUT_PAIR_SRC)

    @iron.jit(aiecc_flags=aiecc_flags)
    def design(out_tensor: Out):
        ty = np.ndarray[(64,), np.dtype[np.uint8]]
        of_out = ObjectFifo(ty, name="lpo")
        kern = ExternalFunction(
            "lut_pair",
            source_file=str(src),
            arg_types=[ty],
            include_dirs=[cxx_header_path()],
        )

        def core(of_out, k):
            e = of_out.acquire(1)
            k(e)
            of_out.release(1)

        # data_size bounds the unpinned region, which otherwise takes the
        # largest free run on the tile -- here, a bank the tables are pinned to.
        w = Worker(
            core,
            fn_args=[of_out.prod(), kern],
            while_true=False,
            stack_size=2048,
            data_size=4096,
        )

        def seq(c, cons):
            cons.drain(c, wait=True)

        rt = Runtime(seq, [ty, of_out.cons()])
        return Program(iron.get_current_device(), rt, workers=[w]).resolve_program()

    design.compile()
    # The cache root is resolved at import, so read back where the compile
    # actually put the kernel rather than trying to redirect it.
    kernel_dir = design.compilable._kernel_dir
    objects = list(pathlib.Path(kernel_dir).glob("lut_pair*.o"))
    assert objects, f"kernel object not found in {kernel_dir}"
    return objects[0]


def _carries_bitcode(obj, tmp_path):
    import os
    import subprocess

    from aie.utils import config

    ret = subprocess.run(
        [
            config.objcopy_path(),
            f"--dump-section=.llvmbc={tmp_path / 'kernel.bc'}",
            str(obj),
            os.devnull,
        ],
        capture_output=True,
    )
    return ret.returncode == 0


@pytest.mark.supported_devices("npu2")
def test_check_lut_banks_is_one_switch(tmp_path):
    """Asking aiecc for the LUT check is what makes the kernel keep its IR.

    The check reads bitcode that only the kernel compile can preserve, so the
    two are derived from one flag and cannot disagree. Preserving it is not
    free, which is why it stays off until asked for.
    """
    from aie.iron.kernels._common import _detect_arch

    if _detect_arch() != "aie2p":
        pytest.skip("the LUT gather this reads is aie2p")
    assert _carries_bitcode(_lut_pair_object(tmp_path, ["--check-lut-banks"]), tmp_path)
    assert not _carries_bitcode(_lut_pair_object(tmp_path, []), tmp_path)
