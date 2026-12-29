# kernels/_common.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""Shared helpers for the kernels submodules."""

import hashlib
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, TypeVar, get_args, get_origin, overload

import numpy as np
from aie.helpers.npdtypes import (
    NpuDType,
    np_ndarray_type_get_dtype,
    np_ndarray_type_get_shape,
)
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.kernel import ExternalFunction
from aie.utils import get_current_device
from aie.utils.compile.jit.markers import In, InOut, Out
from aie.utils.compile.utils import AIE_API_PREFIX_FLAGS, resolve_target_arch
from aie.utils.verify import Tolerance


class Param:
    """Read-only test-fixture parameter; its ABI determines scalar or tensor.

    The generic harness holds its value fixed across calls. This is not a C++
    operand lifetime: direct designs may pass a new value on every kernel call.
    """


_ROLES = (In, Out, InOut, Param)

_STRICT_FP = ["-ffp-contract=off", "-fno-fast-math"]
# The scalar MoE and SSM kernels stay rolled: unrolled, they overflow aie2's
# 16 KB program memory.
_STRICT_FP_ROLLED = [*_STRICT_FP, "-fno-unroll-loops"]


def _is_tensor_type(arg_type):
    return get_origin(arg_type) is np.ndarray


@dataclass(frozen=True)
class TensorLayout:
    """How a kernel wants one tensor operand laid out.

    ``shape`` is the logical tile. ``pack`` and ``unpack`` are the reversible
    host codec between ``(calls, *shape)`` and ``(calls, storage_elements)``;
    identity is the default. ``stream`` is the DMA transform
    (``to_stream``) a design applies on the hop that feeds this operand
    to the kernel or drains it, ``None`` when the operand streams as stored;
    ``block`` is the micro-tile the kernel consumes or produces, ``(r, s)``
    for an MMUL operand. The codec is built from the same two facts, so the
    host and the design agree by construction. None of this is an algorithm
    or a whole-problem iteration schedule.
    """

    shape: tuple[int, ...]
    pack: Callable | None = None
    unpack: Callable | None = None
    stream: TensorAccessPattern | None = None
    block: tuple[int, ...] | None = None

    def encode(self, values):
        values = np.asarray(values).reshape(-1, *self.shape)
        return self.pack(values) if self.pack else values.reshape(len(values), -1)

    def decode(self, values, *, calls=1):
        values = np.asarray(values).reshape(calls, -1)
        return (
            self.unpack(values) if self.unpack else values.reshape(calls, *self.shape)
        )


@dataclass(frozen=True)
class Trace:
    """How a kernel's ``event0()``/``event1()`` markers bracket one call.

    ``Trace.whole_call()``: one pair brackets every call of the entry symbol
    and nothing it calls emits another, so each trace interval is one call.
    ``Trace.none(reason)``: a call emits no marker. ``Trace.partial(reason)``:
    markers exist but do not bracket each call exactly once (around an inner
    loop, or skipped on an early return), so intervals cannot be attributed
    to calls. ``test_kernel_trace_markers.py`` checks the declaration against
    the compiled IR of every library build.
    """

    shape: str
    reason: str | None = None

    def __post_init__(self):
        if self.shape not in ("whole_call", "none", "partial"):
            raise ValueError(f"unknown trace shape {self.shape!r}")
        if (self.shape == "whole_call") != (self.reason is None):
            raise ValueError("only an untimed trace shape carries a reason")

    @classmethod
    def whole_call(cls):
        return cls("whole_call")

    @classmethod
    def none(cls, reason: str):
        return cls("none", reason)

    @classmethod
    def partial(cls, reason: str):
        return cls("partial", reason)


@dataclass(frozen=True)
class Build:
    """The branch of a kernel's source that one compile selects.

    Attributes:
        arch: The architecture compiled for, as ``resolve_target_arch`` names it.
        portable: Compiled with ``AIE_KERNELS_PORTABLE``, which turns every
            ``AIE_TUNED_*`` branch off and builds the untuned one.
    """

    arch: str
    portable: bool = False

    @property
    def tuned(self) -> str:
        """The ``AIE_TUNED_*`` branch compiled: ``arch``, or ``"portable"``."""
        return "portable" if self.portable else self.arch


@dataclass(frozen=True)
class KernelContract:
    """What a kernel computes, declared next to the factory that builds it.

    ``arg_types`` fixes each argument's shape and dtype; the contract adds
    what types cannot say, so ``aie.iron.algorithms.kernel_design`` can
    build, run and judge any factory from this one declaration.

    Attributes:
        roles: ``In``, ``Out``, ``InOut`` or ``Param`` per argument (the
            first three are the ``@iron.jit`` markers). ``InOut`` is
            accumulated into, so it needs an initializer. ``Param`` is a
            scalar or a read-only tensor the generic builder holds fixed
            across its calls; the argument type decides which. Several
            outputs are allowed, in argument order.
        reference: The host implementation, and the arithmetic model (a
            saturating kernel's reference clips). Called with every unbound
            non-output argument in order: ``In`` tiles as ``(calls, n)``
            arrays, ``Param`` values as arrays or numbers. Returns the
            output for all calls, a tuple for several outputs. ``None``,
            without ``per_build``, builds the kernel but does not judge it.
        tolerance: How close the device must come; ``None`` is
            ``Tolerance.default_for`` the output dtype.
        per_build: ``(build, reference, tolerance)`` for each of ``BUILDS``,
            for a kernel whose arithmetic or measured bound differs by build:
            a LUT one build reads and another does not, a bound measured on
            each arch. ``reference`` and ``tolerance`` are then ``None``, and
            ``for_build`` picks the row of the build that produced an output,
            once that is known.
        true_function: The function the kernel approximates, for error
            reports, where the reference (or a build's row) models the kernel
            instead, as a LUT build's does. ``None``: the reference is it.
        ops_per_call: Arithmetic operations per call; ``None`` means one
            per output element.
        out_valid: Meaningful leading elements of a DMA-padded output tile;
            ``None`` means the whole tile.
        sample: ``sample(rng, calls) -> list[np.ndarray]`` for inputs with
            structure a dtype cannot express; ``None`` draws random data.
        acc_dtype: The accumulator type, or ``None`` when nothing
            accumulates. With ``reduction`` it bounds the inputs so the
            accumulator cannot overflow.
        reduction: Terms summed into one output element per call; ``None``
            means one.
        setup: A kernel to run once on the core first (``conv_even`` sets
            the rounding mode a bf16 store needs); ``None`` when the source
            sets its own mode or narrows nothing. A Worker handed the kernel
            calls it before its loop.
        unsupported: Why the builder cannot run this kernel, or ``None``. A
            kernel with no output argument (a cascade PUT half) says so here.
        layouts: A ``TensorLayout`` per argument; ``None`` is identity.
        parameter_bindings: ``(index, value)`` pairs fixing ``Param``
            operands, counts included; the rest come from the caller.
        initializers: ``(index, factory)`` pairs for ``InOut`` arguments and
            tensor ``Param`` ones the kernel writes, such as a running state;
            ``factory(fn)`` returns the kernel that initializes the buffer
            before each call.
        out_offset: ``(index, step)`` for a kernel that writes ``step``
            elements of its one ``Out`` per call, at the offset it reads
            from bound scalar ``Param`` ``index``. The builder then hands
            every call the same output tile, passes ``call * step`` as the
            offset and drains the tile once, so the calls must fill it
            exactly. ``None``: each call writes a whole tile of its own.
        call_index: The bound scalar ``Param`` the builder sets to each
            call's index, 0 first, for a kernel whose state carries from one
            call to the next and restarts at 0. The reference sees every
            call at once, in order. ``None``: the bound value holds.
        out_last: Whether only the last of the calls writes the one ``Out``,
            the earlier ones building up state the core keeps (with
            ``call_index``), as a reduction split across calls does. The
            builder hands every call the same output tile and drains it
            once, and the reference returns that one tile.
        required_calls: The exact positive number of calls needed to produce
            the output of an ``out_last`` kernel; required when ``out_last``
            is set, otherwise ``None``.
        even_calls: Whether every call does the same work. Timing then
            reports the cheapest call, the rest being the core waiting;
            calls of unequal work (each its own chunk of a resample) report
            the median call.
        trace: The ``Trace`` shape of the kernel's markers. Every
            library factory declares one; ``None`` (undeclared) is only for
            ad-hoc kernels, and ``cycles_per_call`` refuses it.
        uses_lut: Whether the kernel gathers through an ``aie::lut<4>`` table
            pair, so a build should verify the two tables land in different
            banks. Set it on the contract, not per source file: the LUT often
            comes in through a header (``lut_based_ops.h``, ``lut_inv.h``).
        alignments: ``(index, bytes)`` pairs for arguments the kernel loads
            as whole vectors from their start, so they must begin at a
            multiple of ``bytes``. A call handed a ``memref.view`` at a
            constant offset that breaks one raises.

    Overflow, rounding and NaN handling are not declared twice: the
    reference is the arithmetic model and the tolerance the slack against it.
    """

    roles: tuple[type, ...]
    reference: Callable[..., np.ndarray | tuple[np.ndarray, ...]] | None = None
    tolerance: Tolerance | None = None
    true_function: Callable[..., np.ndarray | tuple[np.ndarray, ...]] | None = None
    ops_per_call: int | None = None
    out_valid: int | None = None
    sample: Callable[..., list] | None = None
    acc_dtype: type | None = None
    reduction: int | None = None
    setup: Callable[[], object] | None = None
    unsupported: str | None = None
    layouts: tuple[TensorLayout | None, ...] = ()
    parameter_bindings: tuple[tuple[int, object], ...] = ()
    initializers: tuple[tuple[int, Callable], ...] = ()
    out_offset: tuple[int, int] | None = None
    call_index: int | None = None
    out_last: bool = False
    required_calls: int | None = None
    even_calls: bool = True
    trace: Trace | None = None
    uses_lut: bool = False
    alignments: tuple[tuple[int, int], ...] = ()
    per_build: tuple[tuple[Build, Callable | None, Tolerance | None], ...] = ()

    def __post_init__(self):
        bad = [r for r in self.roles if r not in _ROLES]
        if bad:
            names = ", ".join(r.__name__ for r in _ROLES)
            raise ValueError(f"unknown kernel argument role(s) {bad}; use {names}")
        # A kernel with no data arguments at all (set_rounding sets core state)
        # has nothing to be the output. A cascade PUT half has none either:
        # its result leaves on the cascade stream, which is not an argument,
        # so the builder cannot judge it and the contract must say so.
        n_out = self.roles.count(Out) + self.roles.count(InOut)
        if self.roles and not n_out and self.unsupported is None:
            raise ValueError("a kernel contract needs at least one Out or InOut role")
        if self.layouts and len(self.layouts) != len(self.roles):
            raise ValueError("layouts must have one entry per argument")
        bound = dict(self.parameter_bindings)
        if len(bound) != len(self.parameter_bindings) or any(
            not isinstance(i, (int, np.integer))
            or i < 0
            or i >= len(self.roles)
            or self.roles[i] is not Param
            for i in bound
        ):
            raise ValueError("parameter_bindings must name distinct Param arguments")
        initialized = dict(self.initializers)
        if len(initialized) != len(self.initializers) or any(
            i < 0 or i >= len(self.roles) or self.roles[i] not in (InOut, Param)
            for i in initialized
        ):
            raise ValueError("initializers must name distinct InOut or Param arguments")
        if self.out_offset is not None:
            index, step = self.out_offset
            if index not in bound or self.roles.count(Out) != 1 or InOut in self.roles:
                raise ValueError(
                    "out_offset needs a bound Param offset and exactly one Out"
                )
            if step < 1:
                raise ValueError(f"out_offset step must be >= 1, got {step}")
        if self.call_index is not None and (
            self.call_index not in bound
            or self.out_offset is not None
            and self.out_offset[0] == self.call_index
        ):
            raise ValueError(
                "call_index needs a bound Param that out_offset does not set"
            )
        if self.out_last and (
            self.call_index is None
            or self.out_offset is not None
            or self.roles.count(Out) != 1
            or InOut in self.roles
        ):
            raise ValueError(
                "out_last needs call_index, exactly one Out and no out_offset"
            )
        if self.out_last:
            if (
                not isinstance(self.required_calls, (int, np.integer))
                or isinstance(self.required_calls, (bool, np.bool_))
                or self.required_calls < 1
            ):
                raise ValueError("out_last needs a positive integer required_calls")
        elif self.required_calls is not None:
            raise ValueError("required_calls needs out_last")
        if self.reduction is not None and self.reduction < 1:
            raise ValueError(f"reduction must be >= 1, got {self.reduction}")
        if self.unsupported is not None and not self.unsupported:
            raise ValueError("unsupported must be a reason, or None")
        if any(
            not 0 <= i < len(self.roles) or align < 1 for i, align in self.alignments
        ):
            raise ValueError("alignments must name arguments with positive byte counts")
        if self.per_build:
            builds = [build for build, _, _ in self.per_build]
            if len(set(builds)) != len(builds) or set(builds) != set(BUILDS):
                raise ValueError(f"per_build must have one row for each of {BUILDS}")
            if self.reference is not None or self.tolerance is not None:
                raise ValueError(
                    "a per_build contract leaves reference and tolerance to its rows"
                )

    def for_build(self, build: Build) -> "KernelContract":
        """Return this contract with the reference and tolerance of ``build``'s row.

        A contract without ``per_build`` is the same for every build.

        Raises:
            ValueError: When ``per_build`` has no row for ``build``.
        """
        if not self.per_build:
            return self
        for row, reference, tolerance in self.per_build:
            if row == build:
                return replace(
                    self, reference=reference, tolerance=tolerance, per_build=()
                )
        raise ValueError(f"no per_build row for {build}")

    @property
    def out_indices(self) -> tuple[int, ...]:
        """Output argument positions, in declaration order."""
        return tuple(i for i, r in enumerate(self.roles) if r in (Out, InOut))

    @property
    def out_index(self) -> int:
        """Position of the one output, written (``Out``) or accumulated into (``InOut``).

        Raises for a kernel with several outputs: code that must handle any
        kernel reads ``out_indices``.
        """
        if len(self.out_indices) > 1:
            raise ValueError("multiple outputs: use out_indices")
        roles = list(self.roles)
        if Out in roles:
            return roles.index(Out)
        if InOut in roles:
            return roles.index(InOut)
        raise ValueError(
            "this kernel has no output argument (it emits on the cascade), so "
            "there is nothing to size or judge on its own"
        )

    @property
    def accumulates(self) -> bool:
        """Whether the kernel reads its output back (``InOut``), as ``C += A * B`` does."""
        return InOut in self.roles

    def reference_indices(self) -> list[int]:
        """Argument positions handed to ``reference``, in order.

        An ``InOut`` output is excluded like an ``Out`` one: the reference
        computes the result from the declared initializer's state. The
        builder initializes the buffer before each independent tile call.
        """
        bound = dict(self.parameter_bindings)
        return [
            i
            for i, r in enumerate(self.roles)
            if r not in (Out, InOut) and i not in bound
        ]

    def validate_types(self, arg_types):
        """Validate contracts against NumPy tensor aliases and scalar dtypes.

        Raw MLIR types remain usable by ExternalFunction, but the host contract
        requires NumPy declarations for sampling, layouts and references.
        """
        if len(arg_types) != len(self.roles):
            raise ValueError("roles must have one entry per argument")
        bound = dict(self.parameter_bindings)
        for i, (role, arg_type) in enumerate(zip(self.roles, arg_types)):
            tensor = _is_tensor_type(arg_type)
            if tensor:
                try:
                    np_ndarray_type_get_shape(arg_type)
                    dtype = np_ndarray_type_get_dtype(arg_type)
                except (AssertionError, IndexError, TypeError) as exc:
                    raise ValueError(
                        f"argument {i}: expected np.ndarray[shape, np.dtype[dtype]]"
                    ) from exc
            else:
                dtype = arg_type
            if dtype not in get_args(NpuDType):
                raise ValueError(
                    f"argument {i}: kernel contracts require NumPy tensor aliases "
                    "or supported NumPy scalar dtypes"
                )
            if not tensor and role is not Param:
                raise ValueError(f"argument {i}: scalar arguments require Param")
            if self.layouts and self.layouts[i] is not None and not tensor:
                raise ValueError(f"argument {i}: layouts require tensor arguments")
            if i not in bound:
                continue
            value = bound[i]
            if tensor:
                value = np.asarray(value)
                layout = self.layouts[i] if self.layouts else None
                shape = (
                    layout.shape
                    if layout is not None
                    else np_ndarray_type_get_shape(arg_type)
                )
                if value.ndim == 0 or value.size != int(np.prod(shape)):
                    raise ValueError(
                        f"argument {i}: tensor parameter must contain {shape} elements"
                    )
            elif not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f"argument {i}: expected scalar parameter")


@dataclass(frozen=True)
class ArchTraits:
    """What the kernel sources assume of one architecture.

    One row of ``aie_kernels/aie_arch.h``, which the C++ side reads;
    ``test_arch_traits.py`` compiles the two against each other.

    Attributes:
        name: The architecture, as ``resolve_target_arch`` names it.
        aie_arch: The compiler's ``__AIE_ARCH__``.
        device: The ``from_name`` device a factory models when none is bound.
        bf16_lanes: bf16 lanes in one vector multiply, the width the sources
            walk a buffer at. A tile has to be whole vectors of it.
        native_tanh: Has a tanh instruction; otherwise tanh reads a LUT.
        native_exp2: Has an exp2 instruction; otherwise exp2 is a polynomial.
        bfp16: Has the bfp16ebs8 block type.
        ctz_popcount: Peano lowers ``__builtin_ctz`` and ``__builtin_popcount``.
        lut_16b_run: uint16 entries per bank run in an ``aie::lut`` table.
        entry_rnd_even: A core may be entered in round to nearest even rather
            than the floor crRnd resets to, so a kernel whose shifts rely on
            floor sets it.
    """

    name: str
    aie_arch: int
    device: str
    bf16_lanes: int
    native_tanh: bool
    native_exp2: bool
    bfp16: bool
    lut_16b_run: int
    ctz_popcount: bool
    entry_rnd_even: bool


ARCH_TRAITS = {
    t.name: t
    for t in (
        ArchTraits("aie2", 20, "npu1", 16, False, False, False, 8, False, False),
        ArchTraits("aie2p", 21, "npu2", 32, True, True, True, 16, True, False),
        ArchTraits("aie4", 42, "npu3", 32, True, True, False, 32, True, True),
    )
}

BUILDS = tuple(
    Build(arch, portable) for arch in ARCH_TRAITS for portable in (False, True)
)


def _bound_arch() -> str | None:
    """Return the bound device's architecture, or ``None`` when none is bound.

    Raises:
        RuntimeError: When the bound device's architecture has no kernels.
    """
    device = get_current_device(probe_runtime=False)
    if device is None:
        return None
    arch = resolve_target_arch(device)
    if arch not in ARCH_TRAITS:
        raise RuntimeError(f"aie.iron.kernels has no kernels for {arch} ({device})")
    return arch


def _detect_arch() -> str:
    """Return the bound device's architecture, or ``'aie2'`` when none is bound."""
    return _bound_arch() or "aie2"


def _arch_traits() -> ArchTraits:
    """Return the traits of the architecture ``_detect_arch`` names."""
    return ARCH_TRAITS[_detect_arch()]


def _vector_args(*indices):
    """``alignments`` for arguments every build, portable too, loads as whole vectors."""
    align = {"aie2": 32, "aie2p": 64, "aie4": 64}.get(_detect_arch())
    return tuple((i, align) for i in indices) if align else ()


def _tuned_arch() -> str:
    """Return the arch whose ``AIE_TUNED_*`` code is built, or ``"portable"``.

    A compile-side choice that follows one branch's code (a setup kernel, an
    alignment) keys on this rather than on ``_detect_arch``, so that it pairs
    with the branch built when ``AIE_KERNELS_PORTABLE=1`` asks for every
    kernel's untuned branch. A reference or tolerance is picked by
    ``KernelContract.for_build`` from the build that ran instead.
    """
    if os.environ.get("AIE_KERNELS_PORTABLE") == "1":
        return "portable"
    return _detect_arch()


def _portable_flags() -> tuple[str, ...]:
    """Return the compile flags that select the branch ``_tuned_arch`` names."""
    return ("-DAIE_KERNELS_PORTABLE",) if _tuned_arch() == "portable" else ()


def _kernel_source(relpath: str) -> Path:
    """Return the absolute path to a kernel source file.

    Args:
        relpath: Path under ``aie_kernels/``, e.g. ``'eltwise/scale.cc'``.

    Raises:
        FileNotFoundError: When the source file does not exist.
    """
    from aie.utils import config

    path = Path(config.aie_kernels_dir()) / relpath
    if not path.exists():
        raise FileNotFoundError(f"Kernel source {path} not found")
    return path


def _include_dirs() -> list[str]:
    """Return the standard include directory list for kernel compilation."""
    from aie.utils import config

    return [config.cxx_header_path()]


def _runtime_lib_include(arch: str | None = None) -> str:
    """Return the ``aie_runtime_lib/<ARCH>`` include directory.

    It holds the LUT sources and ``aie_bank_placement.h``, whose portable
    ``AIE_BANK_A``-``AIE_BANK_D`` macros a kernel needs to pin a static to a
    bank.
    """
    from aie.utils import config

    return str(Path(config.aie_runtime_lib_dir()) / (arch or _detect_arch()).upper())


_DTYPE_BIT_WIDTHS = {
    np.dtype(np.uint8): 8,
    np.dtype(np.int16): 16,
    np.dtype(np.int32): 32,
}


def _dtype_to_bit_width(dtype, *, factory_name: str) -> int:
    """Map ``np.uint8 | np.int16 | np.int32`` to 8/16/32.

    Raises:
        ValueError: When *dtype* is not one of the three supported types.
    """
    bit_width = _DTYPE_BIT_WIDTHS.get(np.dtype(dtype))
    if bit_width is None:
        raise ValueError(
            f"{factory_name}: unsupported dtype {dtype}. "
            "Use np.uint8, np.int16, or np.int32."
        )
    return bit_width


def _conv_act_dtype_info(
    base_name: str, act_dtype, *, factory_name: str
) -> tuple[str, list[str]]:
    """Map ``act_dtype`` to ``(func_name, compile_flags)`` for conv kernels.

    Raises:
        ValueError: When *act_dtype* is not ``np.int8`` or ``np.uint8``.
    """
    if act_dtype == np.int8:
        return f"{base_name}_i8", ["-DINT8_ACT"]
    elif act_dtype == np.uint8:
        return f"{base_name}_ui8", []
    else:
        raise ValueError(
            f"{factory_name}(): act_dtype must be np.int8 or np.uint8, "
            f"got {act_dtype}"
        )


def _require_fixed_tile_size(
    factory_name: str, tile_size: int, expected: int = 1024
) -> None:
    """Raise ValueError when ``tile_size`` does not match a hard-coded C++ loop bound."""
    if tile_size != expected:
        raise ValueError(
            f"{factory_name}() tile_size must be {expected} to match the "
            f"hard-coded C++ loop bound, got {tile_size}."
        )


def _require_vector_alignment(
    factory_name: str,
    elems: int,
    per_iter: int,
    *,
    param: str = "tile_size",
) -> None:
    """Require a positive whole number of vectors for a loop without a tail."""
    if elems <= 0:
        raise ValueError(f"{factory_name}() {param} must be positive, got {elems}.")
    if elems % per_iter:
        raise ValueError(
            f"{factory_name}() {param}={elems} is not a multiple of the "
            f"kernel's {per_iter}-element vector step; the tail iteration "
            f"would run past the tile."
        )


def _device():
    """Return the bound device, or the default device of the detected architecture.

    Factories run without a device bound (``_detect_arch`` falls back to
    aie2); anything that reads the target model goes through here so that
    fallback is the same everywhere.
    """
    from aie.iron.device import from_name
    from aie.utils import get_current_device

    device = get_current_device(probe_runtime=False)
    if device is None:
        device = from_name(_arch_traits().device)
    return device


def _min_dma_aligned_elems(dtype) -> int:
    """Return the fewest elements whose byte size the shim DMA can address.

    The DMA moves whole address-generation granules (32 bits on aie2 and
    aie2p, from the target model). A 1-element output tile is fine for
    ``int32`` but only 2 bytes for ``bfloat16``, so a kernel whose C++ side
    writes a single value still needs a tile type with enough elements.
    """
    align = _device().address_gen_granularity // 8
    itemsize = np.dtype(dtype).itemsize
    return max(1, (align + itemsize - 1) // itemsize)


def _arg_type_key(t):
    """Hashable key for one entry of ``arg_types`` (part of a kernel's identity)."""
    if get_origin(t) is np.ndarray:
        shape, inner = get_args(t)
        dtype = get_args(inner)[0] if get_origin(inner) is np.dtype else inner
        return ("ndarray", tuple(shape), str(dtype))
    return repr(t)


_KernelT = TypeVar("_KernelT", bound=ExternalFunction)


@overload
def _make_extern(
    func_name: str,
    source_path: "Path | str",
    arg_types: list,
    *,
    compile_flags: list[str] | None = None,
    use_chess: bool = False,
    inline: bool = False,
    object_file_name: str | None = None,
    contract: KernelContract | None = None,
    cls: type[_KernelT],
    include_dirs: list[str] | None = None,
    no_lock_acquires: bool = False,
) -> _KernelT: ...


@overload
def _make_extern(
    func_name: str,
    source_path: "Path | str",
    arg_types: list,
    *,
    compile_flags: list[str] | None = None,
    use_chess: bool = False,
    inline: bool = False,
    object_file_name: str | None = None,
    contract: KernelContract | None = None,
    include_dirs: list[str] | None = None,
    no_lock_acquires: bool = False,
) -> ExternalFunction: ...


def _make_extern(
    func_name: str,
    source_path: "Path | str",
    arg_types: list,
    *,
    compile_flags: list[str] | None = None,
    use_chess: bool = False,
    inline: bool = False,
    object_file_name: str | None = None,
    contract: KernelContract | None = None,
    cls: type[ExternalFunction] = ExternalFunction,
    include_dirs: list[str] | None = None,
    no_lock_acquires: bool = False,
) -> ExternalFunction:
    """Construct an ExternalFunction with the standard include_dirs.

    ``contract`` (a ``KernelContract``) is what harnesses and tests read
    to build, run and judge the kernel generically; every factory passes
    one. ``cls`` is the class to construct, for factories whose kernels have
    more to say than a plain ``ExternalFunction`` (``linalg.MatrixKernel``).
    ``include_dirs`` replaces the standard include path.

    ``inline`` uses Peano's always-inline LLVM IR and merge linking. Inline
    factories must use distinct C++ symbol names for distinct variants because
    LLVM IR cannot use the object-file symbol-prefix mechanism.

    Equal parameters give equal kernels, which share one object and one
    declaration. Different parameterizations get distinct
    ``object_file_name``s — the latter is auto-suffixed with a short
    digest of the identity so per-parameterization .o files don't
    overwrite each other on disk.

    ``use_chess`` selects the Chess (xchesscc) compiler instead of Peano
    for this kernel's .o build.  See
    `ExternalFunction` for the design-level
    contract: all EFs in a single ``@iron.jit`` design must share the
    same toolchain choice (mixed peano/chess is rejected at compile
    time).

    ``object_file_name`` names the output explicitly instead of deriving it
    from the identity. Two factories that bind different symbols of the
    same translation unit with identical compile flags can name the same
    object, and ``ExternalFunction``
    then gives both one ``KernelObject``: one compile, one link artifact,
    where separate digest-named objects would each carry every symbol of
    the ``.cc`` and collide at link.
    """
    flags_tuple = tuple(compile_flags or []) + _portable_flags()
    # A source that includes aie_api reads it first, so a precompiled header of it
    # builds the same object.
    if not use_chess and "#include <aie_api/aie.hpp>" in Path(source_path).read_text():
        flags_tuple += AIE_API_PREFIX_FLAGS
    arg_keys = tuple(_arg_type_key(t) for t in arg_types)
    # One source serves every arch, so the arch is part of the kernel's identity.
    identity = (
        func_name,
        str(source_path),
        tuple(include_dirs or ()),
        arg_keys,
        flags_tuple,
        use_chess,
        _detect_arch(),
    )
    if inline:
        if use_chess:
            raise ValueError("inline kernels require Peano, not Chess")
        # Keep existing object artifact identities unchanged.
        identity += ("inline",)

    # The object_file_name suffix must distinguish every distinct identity,
    # not just compile_flags — otherwise two helper calls with the same
    # name + flags but different source / arg_types would generate
    # ExternalFunctions with identical .o filenames and trip the collision
    # check in ExternalFunction.__init__ (or, if both passed it, would
    # silently overwrite each other on disk).
    if object_file_name is not None:
        # An explicit name is the whole identity of the object: no digest
        # suffix, and (below) no symbol prefix, so every binding of that
        # translation unit resolves to the one KernelObject.
        digest = None
    else:
        # 8 hex chars of sha256 — short enough not to bloat MLIR strings,
        # wide enough that the chance of two distinct identities colliding
        # is vanishingly small (~2^-32).
        digest = hashlib.sha256(repr(identity).encode()).hexdigest()[:8]
        object_file_name = f"{func_name}_{digest}{'.ll' if inline else '.o'}"

    # Prefix the SYMBOL name with the digest whenever this is a parameterized
    # kernel.  Two helper calls with different parameterizations compile two
    # .o files that would otherwise BOTH export the same C symbol — MLIR
    # rejects the duplicate `func.func` declaration and the linker rejects the
    # duplicate symbol.  Prefixing with ``<digest>`` gives each
    # parameterization a unique symbol; the rename is applied via the existing
    # ``symbol_prefix`` plumbing in ExternalFunction.
    #
    # Both the symbol AND ``object_file_name`` must be a pure function of the
    # kernel's identity (``digest``), never of registration order.  A separate
    # build reuses a kernel's .o by filename and then links against the symbol
    # it exports; if either depended on "is another same-named instance already
    # registered?", the full-model ``make objs`` cache and a per-block design
    # would disagree (one emits the unprefixed name, the other the prefixed
    # one), breaking .o reuse — undefined symbol at link, or a missing-file
    # copy.  ``digest`` is a pure function of ``identity``, so prefixing every
    # parameterized variant unconditionally keeps the symbol and the
    # suffix-form ``f"{func_name}_{digest}.o"`` filename identical across builds.
    # An explicit ``object_file_name`` leaves ``digest`` None and the symbol
    # unprefixed.
    #
    # Chess exception: the symbol prefix is applied post-compile via
    # ``llvm-objcopy --redefine-sym`` (see compile_external_kernel), which only
    # understands ELF — it corrupts xchesscc-produced objects ("Invalid section
    # index ... when converting EOL-table").  So a chess kernel must NOT carry a
    # symbol_prefix; it keeps the bare symbol baked into its .cc, so two
    # variants of one chess kernel cannot share a design: resolving the second
    # finds the first's declaration with a different object and raises.  The .o
    # *filename* stays the deterministic suffix form regardless -- only the
    # symbol rename is skipped.
    symbol_prefix = None if use_chess or inline else digest

    extern = cls(
        func_name,
        object_file_name=object_file_name,
        source_file=str(source_path),
        arg_types=arg_types,
        include_dirs=include_dirs or _include_dirs(),
        compile_flags=list(flags_tuple),
        symbol_prefix=symbol_prefix,
        use_chess=use_chess,
        inline=inline,
        contract=contract,
        no_lock_acquires=no_lock_acquires,
    )
    if contract is not None:
        contract.validate_types(extern.arg_types())
    # The factory picked its source, flags and contract for this arch; a
    # design that compiles it for another one fails there, not in Peano.
    extern.built_for_arch = _detect_arch()
    return extern
