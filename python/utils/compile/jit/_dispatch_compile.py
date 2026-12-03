# _dispatch_compile.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""Build a host DLL from aiecc's parameterized transaction output.

All runtime-sequence lowering and C++ translation belong to aiecc, including
materialization, reconfiguration expansion, and PDI-ID assignment. This module
only checks the final scalar ABI and compiles the generated host source.
Libraries are published under immutable content-addressed names and never
loaded by the compiler, so rebuilds
cannot replace a mapped generation or pin a staging DLL on Windows.
"""

from __future__ import annotations

import functools
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import get_args

from aie.helpers.npdtypes import NpuDType
from aie.helpers.util import try_convert_np_type_to_mlir_type
from aie.ir import (  # pyright: ignore[reportMissingImports]
    Context,  # pyright: ignore[reportAttributeAccessIssue]
    IndexType,  # pyright: ignore[reportAttributeAccessIssue]
    IntegerType,  # pyright: ignore[reportAttributeAccessIssue]
    MemRefType,  # pyright: ignore[reportAttributeAccessIssue]
    MLIRError,  # pyright: ignore[reportAttributeAccessIssue]
    Module,  # pyright: ignore[reportAttributeAccessIssue]
    StringAttr,  # pyright: ignore[reportAttributeAccessIssue]
    UnrankedMemRefType,  # pyright: ignore[reportAttributeAccessIssue]
    WalkResult,  # pyright: ignore[reportAttributeAccessIssue]
)
from aie.utils import config
from aie.utils.compile.utils import (
    KERNEL_PROFILE_NAME,
    SHARED_LIB_SUFFIX,
    host_shared_lib_cmd,
)

from . import _manifest


class DispatchCompileError(RuntimeError):
    """Raised when the dynamic dispatch bridge cannot be built for a design."""


def _scalar_c_type(mlir_type) -> str:
    """C spelling used by the EmitC translator for a runtime scalar."""
    if isinstance(mlir_type, IndexType):
        return "size_t"
    if isinstance(mlir_type, IntegerType):
        integer = IntegerType(mlir_type)
        if integer.width == 1:
            return "bool"
        if integer.width in (8, 16, 32, 64):
            prefix = "u" if integer.is_unsigned else ""
            return f"{prefix}int{integer.width}_t"
    raise TypeError(f"Unsupported dispatch scalar MLIR type: {mlir_type}")


@functools.cache
def _npu_scalar_c_type(declared) -> str | None:
    with Context():
        mlir_type = try_convert_np_type_to_mlir_type(declared)
        if isinstance(mlir_type, (IndexType, IntegerType)):
            return _scalar_c_type(mlir_type)
    return None


def dispatch_scalar_c_type(declared) -> str:
    """Return the scalar's C ABI type using Runtime's NumPy-to-MLIR conversion."""
    if declared in get_args(NpuDType) and (c_type := _npu_scalar_c_type(declared)):
        return c_type
    raise TypeError(
        f"Unsupported DispatchTime[{getattr(declared, '__name__', declared)}]: "
        "use a NumPy integer scalar type supported by Runtime, such as np.int32."
    )


def _check_runtime_sequence_abi(
    module: Module,
    dispatch_params: list[str],
    dispatch_param_types: list,
    entry: str | None = None,
) -> None:
    """Validate the compiler's canonical scalar ABI before loading its builder.

    Memrefs become address patches, not C parameters. Every other argument
    must have a supported scalar ABI. IRON Runtime assigns dispatch block
    arguments in signature order, independently of callback argument order.
    With ``entry``, a ``"device:sequence"`` of a Program with several entries,
    that runtime_sequence is the one checked; without, the module holds one.
    """
    sequences = []
    requires_pdi_resources = False

    def collect(op):
        nonlocal requires_pdi_resources
        if op.name == "aie.runtime_sequence":
            sequences.append(op)
        elif op.name == "aiex.npu.load_pdi":
            requires_pdi_resources = True
        return WalkResult.ADVANCE

    module.operation.walk(collect)
    if entry is not None:
        device, _, sequence = entry.partition(":")
        sequences = [
            op
            for op in sequences
            if "sym_name" in op.attributes
            and StringAttr(op.attributes["sym_name"]).value == sequence
            and "sym_name" in op.parent.attributes
            and StringAttr(op.parent.attributes["sym_name"]).value == device
        ]
        if len(sequences) != 1:
            raise DispatchCompileError(
                f"dispatch bridge of entry {entry!r} names {len(sequences)} "
                "runtime_sequences; it names one."
            )
    elif len(sequences) != 1:
        raise DispatchCompileError(
            "dispatch bridge requires exactly one runtime_sequence; "
            f"found {len(sequences)}."
        )
    if requires_pdi_resources:
        raise DispatchCompileError(
            "The Python dispatch runtime cannot supply load_pdi resources. "
            "Use aiecc --get-npu-cpp with a native host that packages the "
            "referenced PDIs, or specialize all dispatch parameters and use "
            "full_elf=True."
        )
    if len(dispatch_param_types) != len(dispatch_params):
        raise DispatchCompileError(
            "Every DispatchTime[T] parameter must have a declared scalar type."
        )
    c_types = []
    for arg in sequences[0].regions[0].blocks[0].arguments:
        if isinstance(arg.type, (MemRefType, UnrankedMemRefType)):
            continue
        try:
            c_types.append(_scalar_c_type(arg.type))
        except TypeError as e:
            raise DispatchCompileError(str(e)) from None
    if len(c_types) != len(dispatch_params):
        raise DispatchCompileError(
            f"the generated builder takes {len(c_types)} scalar parameter(s) "
            f"but the design declares {len(dispatch_params)} DispatchTime[T] "
            f"param(s) ({dispatch_params!r}). Check that every DispatchTime[T] "
            "value is forwarded once into Runtime(seq, fn_args=[...])."
        )
    for c_type, name, declared in zip(c_types, dispatch_params, dispatch_param_types):
        expected = dispatch_scalar_c_type(declared)
        if expected != c_type:
            raise DispatchCompileError(
                f"DispatchTime[T] parameter {name!r} is declared as "
                f"{getattr(declared, '__name__', declared)} (C {expected}) but "
                f"the generated builder takes {c_type} in that position. The "
                "scalar block-argument ABI must match signature order "
                f"({dispatch_params!r})."
            )


def compile_dispatch_bridge(
    kernel_dir: Path,
    dispatch_params: list[str],
    dispatch_param_types: list,
    entry: str | None = None,
    add: bool = False,
) -> Path:
    """Build an immutable dispatch library under the kernel-directory lock.

    The build's seconds are written to ``KERNEL_PROFILE_NAME`` in `kernel_dir`
    as ``"dispatch_bridge_s"``. With ``entry``, a ``"device:sequence"`` of a
    Program with several entries, the library is that entry's, from aiecc's
    builder of its sequence (``dispatch_gen_<device>_<sequence>.cpp``).

    Args:
        kernel_dir: The build's kernel directory, holding aiecc's
            ``npu_lowered.mlir`` and the sequence builders.
        dispatch_params: The ``DispatchTime`` parameter names, in signature
            order.
        dispatch_param_types: Their types, in the same order.
        entry: The ``"device:sequence"`` whose library to build, or None for
            the one entry.
        add: The library is one of a build's several, the first already
            built: its seconds add to theirs rather than replace an earlier
            build's.

    Returns:
        The library's path in `kernel_dir`.

    Raises:
        DispatchCompileError: If aiecc's outputs are missing, the sequence's
            scalar arguments do not match `dispatch_params`, or the host C++
            compile fails.
    """
    start = time.perf_counter()
    lowered_mlir = kernel_dir / "npu_lowered.mlir"
    gen_cpp = kernel_dir / (
        "dispatch_gen.cpp"
        if entry is None
        else f"dispatch_gen_{entry.replace(':', '_')}.cpp"
    )
    for path in (lowered_mlir, gen_cpp):
        if not path.is_file():
            raise DispatchCompileError(
                f"{path} does not exist; expected aiecc's "
                "--get-npu-cpp and --get=npu_lowered.mlir outputs."
            )
    with Context():
        try:
            module = Module.parse(lowered_mlir.read_text())
            _check_runtime_sequence_abi(
                module, dispatch_params, dispatch_param_types, entry
            )
        except (MLIRError, RuntimeError) as e:
            raise DispatchCompileError(f"dispatch bridge ABI validation: {e}") from e
    # Keep linker companions (.lib/.exp on Windows) in the same cleanup scope.
    with tempfile.TemporaryDirectory(
        prefix="dispatch.staging.", dir=kernel_dir
    ) as tmpdir:
        staging = Path(tmpdir) / f"dispatch{SHARED_LIB_SUFFIX}"
        try:
            cmd = host_shared_lib_cmd(
                gen_cpp, staging, opt="-O2", includes=[config.runtime_header_path()]
            )
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except (OSError, subprocess.CalledProcessError) as e:
            # MSVC's linker reports on stdout what clang++ only summarizes on
            # stderr, such as the symbol it could not resolve.
            detail = (
                "\n".join(s for s in (e.stderr, e.stdout) if s)
                if isinstance(e, subprocess.CalledProcessError)
                else str(e)
            )
            raise DispatchCompileError(f"host C++ compile failed: {detail}") from e
        published = (
            kernel_dir / f"dispatch-{_manifest._digest(staging)}{SHARED_LIB_SUFFIX}"
        )
        if not published.exists():
            staging.replace(published)
    # Read, modified and written whole: the caller holds the kernel-directory lock.
    profile_path = kernel_dir / KERNEL_PROFILE_NAME
    profile = json.loads(profile_path.read_text()) if profile_path.exists() else {}
    earlier = profile.get("dispatch_bridge_s", 0.0) if add else 0.0
    profile["dispatch_bridge_s"] = earlier + time.perf_counter() - start
    profile_path.write_text(json.dumps(profile, indent=1))
    return published
