# compilabledesign.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""CompilableDesign: bundles an MLIR generator with its compile-time configuration.

Pairs an MLIR generator function (or ``.mlir`` file path) with explicit
compile-time parameters and produces an ``xclbin`` + ``insts.bin`` artifact
pair via ``compile()``.

Hashing is split into two halves so callers can distinguish "recipe changed"
from "rebuild needed":

* ``recipe_hash``   — generator identity + compile_kwargs + aiecc/compile flags
* ``artifact_hash`` — source / object content + tool mtimes + target device

``hash(design)`` composes both into a 24-hex cache key; no MLIR generation
needed for a cache lookup.

Generation is memoized per active IRON device via `CompilableDesign._generated`.
Caching the *text* — not the Module — is what makes this safe across MLIR
Contexts: every consumer call re-parses into a fresh ``mlir_mod_ctx()`` and gets
a Module bound to its own Context. The active device is part of the generation
key because kernel factories and ``Program(...)`` creation can specialize on the
current target.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import logging
import math
import operator
import os
import shutil
import sys
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, get_origin

import numpy as np
from aie.dialects.aie import (  # pyright: ignore[reportMissingImports]
    AIEDevice,  # pyright: ignore[reportAttributeAccessIssue]
    DeviceOp,  # pyright: ignore[reportAttributeAccessIssue]
)
from aie.dialects.aiex import (  # pyright: ignore[reportMissingImports]
    ScratchpadParameterOp,  # pyright: ignore[reportAttributeAccessIssue]
)
from aie.extras.context import mlir_mod_ctx  # pyright: ignore[reportMissingImports]
from aie.helpers.errors import hide_internal_frames
from aie.helpers.npdtypes import np_ndarray_type_of
from aie.ir import (  # pyright: ignore[reportMissingImports]
    ArrayAttr,  # pyright: ignore[reportAttributeAccessIssue]
    IntegerAttr,  # pyright: ignore[reportAttributeAccessIssue]
    StringAttr,  # pyright: ignore[reportAttributeAccessIssue]
)
from aie.ir import (  # pyright: ignore[reportMissingImports]
    Module as _Module,  # pyright: ignore[reportAttributeAccessIssue]
)
from aie.utils import config
from aie.utils.compile import (
    NPU_CACHE_HOME,
    compile_external_kernels,
    compile_mlir_module,
    resolve_target_arch,
)
from aie.utils.compile.cache.utils import file_lock
from aie.utils.compile.utils import (
    _aiecc_bool_option,
    _check_lut_banks_enabled,
    _cleanup_failed_compilation,
    _copy_object_files,
)

from . import _manifest
from ._dispatch_compile import (
    compile_dispatch_bridge,
    dispatch_scalar_c_type,
)
from ._dma_size_parser import parse_dma_sizes
from ._explicit_builds import BuildCache
from ._hash import (
    _compute_artifact_hash,
    _compute_hash,
    _compute_recipe_hash,
    _device_identity_key,
    _mask_generator_mutations,
)
from ._introspect import declare
from ._object_cache import KernelObjectCache
from ._serialization import _decode_kwarg, _encode_kwarg, _TensorPlaceholder
from .context import compile_context

# A waiter on this lock is waiting out someone else's *compile*, not just an
# acquisition, so the bound has to exceed a full build rather than a handshake.
# file_lock's own 60s default is well under the AIE compiles this guards -- CI
# budgets individual tests 600-1200s for exactly that reason.
COMPILE_LOCK_TIMEOUT_SECONDS = 1800
# Generation binds the process-wide current device, so one generates at a
# time; the builds after it run concurrently.
_GENERATION_LOCK = threading.RLock()

_MULTI_CONFIGURATION_OUTPUTS = (
    "A Program with more than one configuration, teardown, an init entry or "
    "control-packet configuration loads requires full-ELF compilation and "
    "does not produce xclbin, instruction, wrapped-ELF, standalone-PDI, or "
    "C++ builder outputs."
)
_FULL_ELF_DEVICE_OUTPUTS = (
    "A design for an AIE4 device requires full-ELF compilation and does not "
    "produce xclbin, instruction, wrapped-ELF, standalone-PDI, or C++ builder "
    "outputs."
)

# The Program options forwarded to aiecc. Each is an ``iron.<name>`` module
# attribute, passed as ``--<name with dashes>=true|false``.
_RECONFIGURATION_OPTIONS = (
    "expand_load_pdis",
    "reconfig_teardown",
    "reconfig_init_entry",
    "load_pdi_to_ctrl_pkt",
)
# The options a Program builds as a full ELF. aiecc takes teardown and the
# init entry only there; control-packet loads also have standalone artifacts
# (--get-ctrlpkt), which the JIT's xclbin path cannot run.
_FULL_ELF_OPTIONS = (
    "reconfig_teardown",
    "reconfig_init_entry",
    "load_pdi_to_ctrl_pkt",
)

logger = logging.getLogger(__name__)


def config_param_names(cls) -> frozenset[str]:
    """Names of ``cls.__init__``'s configuration parameters.

    Everything on the constructor except the generator itself and its
    ``compile_kwargs`` (the ``CompileTime[T]`` values).  This is the single
    source of truth for:

    * ``specialize()``'s split of overrides into config vs. ``CompileTime[T]``
      kwargs, and
    * ``@iron.jit``'s detection of config keys (``jit._JIT_CONFIG_KEYS``).

    Deriving it from the signature means a newly added config parameter is
    honored by ``specialize`` and the decorator automatically, instead of being
    silently dropped by a hand-maintained list.
    """
    return frozenset(
        name
        for name in inspect.signature(cls).parameters
        if name not in ("mlir_generator", "compile_kwargs")
    )


@dataclass(frozen=True)
class CacheEntry:
    """Paths returned by `CompilableDesign.get_cache_entry`.

    Unavailable outputs are ``None`` or empty tuples.
    """

    directory: Path
    xclbin: Path | None
    insts: Path | None
    elf: Path | None
    full_elf_kernel: str | None
    pdis: tuple[Path, ...]
    params: Path | None
    lowered_mlir: Path | None
    objects: tuple[Path, ...]
    manifest: Path | None
    dispatch_library: Path | None


@dataclass(frozen=True)
class _CompileConfig:
    use_cache: bool
    compile_flags: tuple[str, ...]
    source_files: tuple[Path, ...]
    include_paths: tuple[Path, ...]
    aiecc_flags: tuple[str, ...]
    object_files: tuple[Path, ...]
    full_elf: bool
    insts_only: bool


@dataclass(frozen=True)
class _GeneratedDesign:
    """A generated design's text, kernels and IRON module attributes.

    The attributes are taken from the live module, so no compile reparses it.
    """

    mlir_text: str
    external_kernels: list
    entry: str | None
    entries: tuple[str, ...]
    configuration_count: int
    reconfiguration: tuple[tuple[str, bool], ...]
    devices: tuple
    scratchpad_parameters: bool

    @classmethod
    def from_module(
        cls, module, mlir_text: str, external_kernels: list
    ) -> "_GeneratedDesign":
        """Record `mlir_text` with the IRON attributes of `module`, its parse."""
        attributes = module.operation.attributes
        entry = attributes.get("iron.entry")
        entries = attributes.get("iron.entries")
        count = attributes.get("iron.configuration_count")
        return cls(
            mlir_text=mlir_text,
            external_kernels=external_kernels,
            entry=entry.value if entry is not None else None,
            entries=(
                tuple(StringAttr(name).value for name in ArrayAttr(entries))
                if entries is not None
                else ((entry.value,) if entry is not None else ())
            ),
            configuration_count=count.value if count is not None else 1,
            reconfiguration=tuple(
                (name, attributes[f"iron.{name}"].value)
                for name in _RECONFIGURATION_OPTIONS
                if f"iron.{name}" in attributes
            ),
            devices=tuple(
                AIEDevice(IntegerAttr(op.attributes["device"]).value)
                for op in module.body.operations
                if isinstance(op, DeviceOp)
            ),
            scratchpad_parameters=any(
                isinstance(op, ScratchpadParameterOp) for op in module.body.operations
            ),
        )

    @property
    def aiecc_options(self) -> list[str]:
        """The aiecc flags the program's own attributes and declarations ask for."""
        options = [
            f"--{name.replace('_', '-')}={str(value).lower()}"
            for name, value in self.reconfiguration
        ]
        if self.scratchpad_parameters:
            options.append("--get-scratchpad-parameters")
        return options

    @property
    def requires_full_elf(self) -> bool:
        """Whether aiecc must build the program as a full ELF.

        A program needs one when it has several configurations or a full-ELF-only
        option, or when one of its devices dispatches nothing else.
        """
        return (
            self.configuration_count > 1
            or any(
                value
                for name, value in self.reconfiguration
                if name in _FULL_ELF_OPTIONS
            )
            or self.has_full_elf_only_device
        )

    @property
    def has_full_elf_only_device(self) -> bool:
        """Whether one of the program's devices dispatches only a full ELF."""
        # aie.iron imports this module.
        from aie.iron.device import NamedDevice

        return any(NamedDevice.of(kind).requires_full_elf for kind in self.devices)

    @property
    def full_elf_outputs_error(self) -> str:
        """Why the program builds no output but a full ELF."""
        if self.has_full_elf_only_device:
            return _FULL_ELF_DEVICE_OUTPUTS
        return _MULTI_CONFIGURATION_OUTPUTS

    @property
    def entry_stream_options(self) -> list[str]:
        """The aiecc flags that keep only the entry's instruction stream.

        An xclbin dispatch runs one stream, so a configuration holding several
        runtimes compiles just its entry's; a full ELF carries them all.
        """
        if self.entry is None:
            return []
        device, sequence = self.entry.split(":")
        return [f"--device-name={device}", f"--sequence-name={sequence}"]

    @property
    def entries_stream_options(self) -> list[str]:
        """The aiecc flags that keep every entry's instruction stream.

        Each entry's stream is its own ``insts_<device>_<sequence>.bin``; the
        entries share one configuration, so one device filter keeps them all.
        """
        device, _ = self.entries[0].split(":")
        return [f"--device-name={device}"]


class CompilableDesign:
    """Bundles an MLIR generator with compile-time parameters.

    Args:
        mlir_generator: A callable that accepts ``CompileTime[T]`` kwargs and
            either returns an MLIR module (e.g., built inside an
            ``mlir_mod_ctx()`` block) or returns ``None`` after building the
            module into the active MLIR context (e.g., via
            ``Program(...).resolve_program()``),
            OR a ``pathlib.Path`` to a pre-written ``.mlir`` file.
        use_cache: When ``True`` (default), a file-system cache keyed by the
            bytecode+kwargs hash is consulted before recompiling.
        compile_kwargs: Values for ``CompileTime[T]`` parameters or explicit integer
            specializations of ``DispatchTime[T]`` parameters.
            Validated against the generator signature via ``inspect.Signature.bind``.
        compile_flags: Extra flags forwarded to the Peano C++ compiler.
        source_files: Paths to C++ kernel source files.  Their content is
            included in the cache key so that edits correctly invalidate the cache.
        include_paths: Extra ``-I`` paths forwarded to the C++ compiler.
            Relative paths resolve against the current directory at construction.
        aiecc_flags: Extra flags forwarded to ``aiecc``.
        object_files: Pre-compiled ``.o`` files to link with.
        insts_only: When ``True``, `compile` lowers only the design's runtime
            sequence to an instruction stream (``aiecc --get-npu-insts``),
            against an image built elsewhere: a foreign xclbin, or one
            configuration's image that many shapes share. No core is
            compiled, but the kernels the design declares are, since buffer
            placement reserves the banks their static data needs.
        full_elf: When ``True``, `compile` emits a single self-contained
            "full" ELF (PDIs + TXN control code) instead of an
            ``xclbin`` + ``insts.bin`` pair.  The ELF is loaded standalone by
            ``XRTHostRuntime`` via ``pyxrt.hw_context(dev, pyxrt.elf(path))``.
    """

    def __init__(
        self,
        mlir_generator: Callable | Path,
        *,
        use_cache: bool = True,
        compile_kwargs: dict[str, Any] | None = None,
        compile_flags: list[str] | None = None,
        source_files: list[str | Path] | None = None,
        include_paths: list[str | Path] | None = None,
        aiecc_flags: list[str] | None = None,
        object_files: list[str | Path] | None = None,
        full_elf: bool = False,
        insts_only: bool = False,
    ):
        self.mlir_generator = mlir_generator
        self._inferred_full_elf = False
        # Freeze all inputs so callers can't mutate config after construction
        # (which would silently invalidate the cache hash). MappingProxyType +
        # tuples are read-only views; equality with plain dict/list still works.
        self.compile_kwargs: Mapping[str, Any] = MappingProxyType(
            dict(compile_kwargs or {})
        )
        self._compile_config = _CompileConfig(
            use_cache=use_cache,
            compile_flags=tuple(compile_flags or ()),
            source_files=tuple(Path(path) for path in (source_files or ())),
            include_paths=tuple(
                Path(path).absolute() for path in (include_paths or ())
            ),
            aiecc_flags=tuple(aiecc_flags or ()),
            object_files=tuple(Path(path) for path in (object_files or ())),
            full_elf=full_elf,
            insts_only=insts_only,
        )

        # Cached artifact paths (set after compile()).
        self._xclbin_path: Path | None = None
        self._inst_path: Path | None = None
        self._dispatch_lib_path: Path | None = None
        # Full-ELF artifacts (set after compile() when full_elf is active).
        self._elf_path: Path | None = None
        self._full_elf_kernel_name: str | None = None
        self._full_elf_init_entry = False
        self._kernel_dir: Path | None = None
        self._entry_tensor_sizes: dict[str, list[int] | None] = {}
        self._generated_cache: dict[tuple, _GeneratedDesign] = {}

        # The generator's declaration, memoised, which split_runtime_args and
        # _generate_uncached read again.
        if callable(mlir_generator):
            self.declaration = declare(mlir_generator)
            sig = self.declaration.signature
            assert sig is not None
            cp = list(self.declaration.params)
            tp = [m.name for m in self.declaration.operands]
            self._dispatch_types = dp_types = {
                m.name: m.dtype for m in self.declaration.per_calls
            }
            dp = list(dp_types)
            sp = self.declaration.scalars
            non_keyword_dispatch = [
                name
                for name in dp
                if sig.parameters[name].kind is not inspect.Parameter.KEYWORD_ONLY
            ]
            if non_keyword_dispatch:
                raise TypeError(
                    f"DispatchTime[T] parameter(s) {non_keyword_dispatch!r} "
                    "must be keyword-only, including defaulted or prebound "
                    "parameters. Place '*' before them in the generator signature."
                )
            self.bound_dispatch_params = tuple(
                name for name in dp if name in self.compile_kwargs
            )
            self.compile_params = list(cp) + list(self.bound_dispatch_params)
            self.tensor_params = list(tp)
            # A design's positional arguments are its tensors, so the only
            # *args a generator may take is a tensor list: every positional
            # the named tensors leave over goes to it, and the generator
            # decides their count from its compile-time parameters (it is
            # handed an empty tuple at generation).
            variadic = [
                name
                for name, p in sig.parameters.items()
                if p.kind is inspect.Parameter.VAR_POSITIONAL
            ]
            self.variadic_tensor_param = variadic[0] if variadic else None
            if variadic and variadic[0] not in self.tensor_params:
                raise TypeError(
                    f"generator parameter *{variadic[0]} must be annotated In, "
                    "Out or InOut: a design's positional arguments are its "
                    "tensors, and only a tensor parameter may take a variable "
                    "number of them."
                )
            self.dispatch_params = [
                name for name in dp if name not in self.bound_dispatch_params
            ]
            self.scalar_params = list(sp)
            normalized_kwargs = dict(self.compile_kwargs)
            for name in dp:
                declared = dp_types[name]
                dispatch_scalar_c_type(declared)
                if name in self.bound_dispatch_params:
                    try:
                        if isinstance(normalized_kwargs[name], (bool, np.bool_)):
                            raise TypeError
                        value = operator.index(normalized_kwargs[name])
                    except TypeError:
                        raise TypeError(
                            f"DispatchTime parameter {name!r} must be specialized "
                            "with an integer, not a nonintegral value."
                        ) from None
                    limits = np.iinfo(declared)
                    lower, upper = limits.min, limits.max
                    if not lower <= value <= upper:
                        raise ValueError(
                            f"DispatchTime parameter {name!r}: {value} is out of "
                            f"range for {declared.__name__} [{lower}, {upper}]."
                        )
                    normalized_kwargs[name] = value
            for name in self.tensor_params:
                if name in normalized_kwargs:
                    normalized_kwargs[name] = np_ndarray_type_of(
                        normalized_kwargs[name]
                    )
            self.compile_kwargs = MappingProxyType(normalized_kwargs)
            # The wrapped T of each DispatchTime[T], in declaration order, so
            # the build can check the generated C parameters against what was
            # declared instead of trusting the count alone.
            self.dispatch_param_types = [dp_types[n] for n in self.dispatch_params]
        else:
            self.declaration = None
            self._dispatch_types = {}
            self.compile_params = []
            self.tensor_params = []
            self.variadic_tensor_param = None
            self.dispatch_params = []
            self.scalar_params = []
            self.dispatch_param_types = []
            self.bound_dispatch_params = ()

        # Active dispatch values never enter compile_kwargs. Explicitly bound
        # dispatch names have already become compile-time parameters above.
        # A tensor name may hold only its type: the tensor itself is a
        # call-time value.
        # Guard 0-A: compile_kwargs holds only compile-time names. Checked at
        # construction because __hash__ can run before any generation, so a
        # misplaced key would reach the cache key first.
        name = getattr(mlir_generator, "__name__", mlir_generator)
        tensor_values = {
            n
            for n in self.tensor_params
            if n in self.compile_kwargs
            and get_origin(self.compile_kwargs[n]) is not np.ndarray
        }
        for kind, misplaced, allowed in (
            (
                "runtime tensors (In/Out/InOut)",
                tensor_values,
                "only their type, np.ndarray[shape, np.dtype[T]]",
            ),
            (
                "runtime scalars (DispatchTime[T])",
                set(self.compile_kwargs) & set(self.dispatch_params),
                "nothing",
            ),
        ):
            if misplaced:
                raise TypeError(
                    f"CompilableDesign for {name!r}: compile_kwargs contains "
                    f"name(s) annotated as {kind}, not CompileTime[T] "
                    f"parameters: {misplaced}.\n"
                    f"  They are supplied at call time; the cache key may hold "
                    f"{allowed}.\n"
                    f"  CompileTime[T] params are: {self.compile_params}."
                )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def use_cache(self) -> bool:
        return self._compile_config.use_cache

    @use_cache.setter
    def use_cache(self, value: bool) -> None:
        self._compile_config = replace(self._compile_config, use_cache=value)

    @property
    def compile_flags(self) -> tuple[str, ...]:
        return self._compile_config.compile_flags

    @compile_flags.setter
    def compile_flags(self, value) -> None:
        self._compile_config = replace(self._compile_config, compile_flags=tuple(value))

    @property
    def source_files(self) -> tuple[Path, ...]:
        return self._compile_config.source_files

    @source_files.setter
    def source_files(self, value) -> None:
        self._compile_config = replace(
            self._compile_config, source_files=tuple(Path(path) for path in value)
        )

    @property
    def include_paths(self) -> tuple[Path, ...]:
        return self._compile_config.include_paths

    @include_paths.setter
    def include_paths(self, value) -> None:
        self._compile_config = replace(
            self._compile_config,
            include_paths=tuple(Path(path).absolute() for path in value),
        )

    @property
    def aiecc_flags(self) -> tuple[str, ...]:
        return self._compile_config.aiecc_flags

    @aiecc_flags.setter
    def aiecc_flags(self, value) -> None:
        self._compile_config = replace(self._compile_config, aiecc_flags=tuple(value))

    @property
    def object_files(self) -> tuple[Path, ...]:
        return self._compile_config.object_files

    @object_files.setter
    def object_files(self, value) -> None:
        self._compile_config = replace(
            self._compile_config, object_files=tuple(Path(path) for path in value)
        )

    @property
    def full_elf(self) -> bool:
        return self._compile_config.full_elf

    @full_elf.setter
    def full_elf(self, value: bool) -> None:
        self._compile_config = replace(self._compile_config, full_elf=value)

    @property
    def insts_only(self) -> bool:
        return self._compile_config.insts_only

    @insts_only.setter
    def insts_only(self, value: bool) -> None:
        self._compile_config = replace(self._compile_config, insts_only=value)

    @property
    def full_elf_requested(self) -> bool:
        """Whether the caller asked for a full ELF.

        False when the design takes one only because its Program composes
        several configurations.
        """
        return self.full_elf and not self._inferred_full_elf

    def _config(self) -> dict[str, Any]:
        """Return the current values of every configuration parameter, keyed by name.

        Mutable public mode fields override their construction-time values.
        Inferred full-ELF mode remains an implementation detail and does not
        become an explicit specialization.
        """
        config = replace(self._compile_config, full_elf=self.full_elf_requested)
        return asdict(config)

    def specialize(self, **overrides) -> "CompilableDesign":
        """Return a new ``CompilableDesign`` with overrides applied.

        Overrides are split by name: those matching a configuration parameter
        (``use_cache``, ``aiecc_flags``, ``full_elf``, …) replace that config;
        all others are treated as compile-time values and merged onto
        ``self.compile_kwargs`` (call-time values winning).  Every other config
        is preserved from ``self``.

        This makes config as retargetable as ``CompileTime[T]`` kwargs — e.g.
        ``design.specialize(full_elf=True)`` re-aims an existing design at the
        full-ELF path, symmetric with ``@iron.jit(full_elf=True)``.

        Explicitly binding a ``DispatchTime[T]`` parameter specializes it to an
        integer constant, removes it from the runtime signature, and includes
        it in the cache key. Generation receives a NumPy scalar of the declared
        dtype so Runtime preserves its width and signedness. Signature defaults
        alone remain dispatch-time.
        """
        config = self._config()
        config_keys = config.keys()
        compile_kwargs = dict(self.compile_kwargs)
        for name, value in overrides.items():
            if name in config_keys:
                config[name] = value
            else:
                compile_kwargs[name] = value
        return CompilableDesign(
            self.mlir_generator,
            compile_kwargs=compile_kwargs,
            **config,
        )

    # amdxdna's MAX_NUM_CUS: the kernels one hardware context configures.
    XCLBIN_KERNELS = 32

    @classmethod
    def chain(
        cls, designs: "list[CompilableDesign]", name: str
    ) -> "list[tuple[CompilableDesign, Path, str]]":
        """Compile ``designs`` into xclbins that each add a design's kernel to the last.

        Each xclbin after the first of a chain is built with
        ``--xclbin-input`` naming the one before, and a chain holds
        ``XCLBIN_KERNELS`` kernels. With more than one design, each kernel is
        named for a short hash of ``name`` and its index, under xclbinutil's
        64-character limit; one design alone keeps the default name.

        Args:
            designs: The designs, in kernel order.
            name: What the kernel names hash.

        Returns:
            Per design, the compiled design, the xclbin carrying its kernel (its
            chain's last) and the kernel's name.
        """
        digest = hashlib.sha256(name.encode()).hexdigest()[:6]
        named = len(designs) > 1
        built, images = [], []
        for index, design in enumerate(designs):
            label = f"f{digest}_op{index}" if named else "MLIR_AIE"
            flags = (
                [
                    f"--xclbin-kernel-name={label}",
                    f"--xclbin-instance-name={label}",
                    f"--xclbin-kernel-id=0x{0x901 + index:x}",
                ]
                if named
                else []
            )
            sources = design.source_files
            if index % cls.XCLBIN_KERNELS:
                flags.append(f"--xclbin-input={images[-1]}")
                # Its content keys this design, so an image rebuilt in place
                # rebuilds every image chained onto it.
                sources = (*sources, images[-1])
            design = design.specialize(
                aiecc_flags=[*design.aiecc_flags, *flags], source_files=sources
            )
            xclbin, _ = design.compile()
            assert xclbin is not None
            images.append(Path(xclbin).resolve())
            built.append((design, label))
        size = cls.XCLBIN_KERNELS
        return [
            (design, images[min(index // size * size + size, len(built)) - 1], label)
            for index, (design, label) in enumerate(built)
        ]

    def compile(
        self,
        xclbin_path: Path | str | None = None,
        inst_path: Path | str | None = None,
        elf_path: Path | str | None = None,
        full_elf_path: Path | str | None = None,
        pdi_path: Path | str | None = None,
        image: "CompilableDesign | Path | str | None" = None,
        npu_cpp_path: Path | str | None = None,
    ) -> tuple[Path | None, Path | None]:
        """Compile the generator to ``(xclbin_path, inst_path)``.

        When both ``xclbin_path`` and ``inst_path`` are given, artifacts are
        written directly to those paths; intermediate files (``.o``, lowered
        ``.mlir``) go to ``<xclbin stem>.prj`` beside them. A build is not
        repeated: if the outputs are exactly as the last build left them, and
        that build had the same recipe, generated MLIR and kernels and read
        inputs that are all unchanged, they are returned without running
        aiecc. The same build made for other paths is copied from
        ``~/.npu/cache/builds/`` instead (except for ``DispatchTime[T]``
        designs). With ``use_cache=False`` every call rebuilds.

        When both are ``None`` (the default), behavior is unchanged: artifacts
        land in ``~/.npu/cache/<hash>/`` and the cache is consulted first.

        Non-dispatch designs require both paths or neither, unless
        ``npu_cpp_path`` replaces ``inst_path`` (returning ``(xclbin_path, None)``).
        Designs with active ``DispatchTime[T]`` parameters instead accept
        ``xclbin_path`` alone (plus optional ``pdi_path``), and return
        ``(xclbin_path, None)``.
        They reject ``inst_path`` and ``elf_path`` because instructions are
        built per call. Their immutable dispatch library stays in
        ``<xclbin stem>.prj``; retrieve it with ``get_dispatch_lib_path()``.

        ``elf_path`` is optional and orthogonal: when set, aiecc also wraps
        the NPU instructions into an ELF (via ``aiebu-asm``) at that path,
        suitable for C++ testbenches that load through ``xrt::elf`` +
        ``xrt::module``.  Requires ``xclbin_path`` / ``inst_path`` to be set
        too — the cache path doesn't track ELF artifacts.

        Full-ELF mode is selected either by ``full_elf=True`` on the design or
        by passing ``full_elf_path`` here.  In this mode a single
        self-contained ELF (PDIs + TXN control code) is produced instead of an
        xclbin + insts pair, and ``compile()`` returns ``(elf_path, None)``.
        With ``full_elf_path`` set the ELF is written there directly, and
        rebuilt only when it is out of date, as for ``xclbin_path``; otherwise
        it lands in the JIT cache as ``<hash>/design.elf``.

        ``pdi_path`` is likewise optional: when set, aiecc writes the
        Programmable Device Image (config data packed by ``bootgen``) to that
        path. It requires an explicit ``xclbin_path``. In default cache mode
        aiecc still emits a ``main.pdi`` into the cache directory — use
        `get_pdi_path` to locate it.

        ``npu_cpp_path`` is likewise optional: when set, aiecc emits the
        runtime sequence as a parameterized C++ TXN builder at that path — the
        same overlay's sequence re-expressed as a function a native caller can
        invoke with its own runtime values, without recompiling, for a "one
        overlay, many shapes" workflow. It requires an explicit ``xclbin_path``
        but not ``inst_path``; omit ``inst_path`` for runtime-valued sequences
        that cannot produce static instructions. It is not available for
        ``DispatchTime[T]`` designs, which already build their own C++ builder
        as the dispatch bridge (retrieve it with ``get_dispatch_lib_path()``).

        Instructions-only designs return ``(None, inst_path)``. ``image`` is
        the image such a stream will run on: a design compiled for it, or
        that build's resolved module (its ``input_with_addresses.mlir``).
        The stream's static design is then checked against the image's
        (``aiecc --check-against-image``), and where they differ the compile
        fails, listing each differing resource and what to pin, rather than
        producing a stream that would program resources the image does not
        have. An instructions-only design with ``DispatchTime[T]`` parameters
        builds no stream but its dispatch library, generating the stream per
        call for that image, and returns ``(None, None)``; retrieve it with
        ``get_dispatch_lib_path()``. It takes no ``inst_path``.
        """
        try:
            self._forget_inferred_full_elf()
            has_dispatch = bool(self.dispatch_params)

            requested_full_elf = self.full_elf_requested or full_elf_path is not None
            if requested_full_elf and has_dispatch:
                raise NotImplementedError(
                    "DispatchTime[T] + full_elf=True is not supported: a full ELF "
                    "bakes one static instruction stream into the ELF at compile "
                    "time, and XRT's full-ELF dispatch path has no instruction-"
                    "buffer argument to swap in a per-call one -- unlike the "
                    "xclbin + insts.bin path. Compile without full_elf for a "
                    "design with DispatchTime[T] parameters."
                )
            if has_dispatch and (inst_path is not None or elf_path is not None):
                raise ValueError(
                    "compile(): DispatchTime[T] designs have no static instructions; "
                    "inst_path and elf_path must be None."
                )
            if has_dispatch and npu_cpp_path is not None:
                raise ValueError(
                    "compile(): DispatchTime[T] designs already build their own "
                    "C++ TXN builder as the dispatch bridge; npu_cpp_path must be "
                    "None. Retrieve it with get_dispatch_lib_path()."
                )
            full_elf = self.full_elf or full_elf_path is not None
            other_outputs = (
                self.insts_only
                or image is not None
                or any(
                    path is not None
                    for path in (
                        xclbin_path,
                        inst_path,
                        elf_path,
                        pdi_path,
                        npu_cpp_path,
                    )
                )
            )
            if self._inferred_full_elf and other_outputs:
                raise ValueError(
                    self._generated_for(full_elf=False).full_elf_outputs_error
                )
            if full_elf and has_dispatch:
                # Architectural boundary, not a TODO: full-ELF bakes one static TXN
                # into the ELF, and XRT's full-ELF dispatch path has no instruction-
                # buffer argument to swap a per-call one into.
                raise NotImplementedError(
                    "DispatchTime[T] + full_elf=True is not supported: a full ELF "
                    "bakes one static instruction stream into the ELF at compile "
                    "time, and XRT's full-ELF dispatch path has no instruction-"
                    "buffer argument to swap in a per-call one -- unlike the "
                    "xclbin + insts.bin path. Compile without full_elf for a "
                    "design with DispatchTime[T] parameters."
                )
            if full_elf and npu_cpp_path is not None:
                raise NotImplementedError(
                    "compile(): npu_cpp_path is not supported with full_elf=True; "
                    "a full ELF bakes one static instruction stream, leaving no "
                    "runtime sequence left to re-express as a C++ builder."
                )
            # A device that dispatches nothing but a full ELF can use no other
            # output, even when full-ELF mode was asked for.
            if (
                full_elf
                and other_outputs
                and self._generated_for(full_elf=False).has_full_elf_only_device
            ):
                raise ValueError(
                    self._generated_for(full_elf=False).full_elf_outputs_error
                )
            if full_elf:
                return self._compile_full_elf(full_elf_path)
            if image is not None and not self.insts_only:
                raise ValueError(
                    "compile(): image= is the image an insts_only design's stream "
                    "runs on; this design builds its own."
                )
            if self.insts_only:
                if (
                    xclbin_path is not None
                    or elf_path is not None
                    or pdi_path is not None
                    or npu_cpp_path is not None
                ):
                    raise ValueError(
                        "compile(): an insts_only design takes inst_path alone "
                        "(or nothing, for the JIT cache); it builds no image."
                    )
                if isinstance(image, CompilableDesign):
                    if image.get_cache_entry() is None:
                        image.compile()
                    entry = image.get_cache_entry()
                    assert entry is not None
                    if entry.lowered_mlir is None:
                        raise ValueError(
                            f"compile(): the image's build left no resolved module "
                            f"in {entry.directory} to check this stream against."
                        )
                    image = entry.lowered_mlir
                return self._compile_insts_only(
                    inst_path, None if image is None else Path(image).resolve()
                )

            if (
                not has_dispatch
                and (xclbin_path is None) != (inst_path is None)
                and not (xclbin_path is not None and npu_cpp_path is not None)
            ):
                raise ValueError(
                    "compile(): xclbin_path and inst_path must be set together "
                    "(both paths to write artifacts directly, or both None to use "
                    f"the JIT cache).  Got xclbin_path={xclbin_path!r}, "
                    f"inst_path={inst_path!r}."
                )

            explicit_paths = xclbin_path is not None
            cache_hash = None
            build_key = ""
            outputs: dict[str, Path] = {}

            if elf_path is not None and (not explicit_paths or inst_path is None):
                raise ValueError(
                    "compile(): elf_path requires explicit xclbin_path + inst_path "
                    "(the JIT cache does not track ELF artifacts)."
                )

            if pdi_path is not None and not explicit_paths:
                raise ValueError(
                    "compile(): pdi_path requires explicit xclbin_path "
                    "(the JIT cache does not track caller-named PDI artifacts; use "
                    "get_pdi_path() to locate the cache-mode main.pdi)."
                )

            if npu_cpp_path is not None and not explicit_paths:
                raise ValueError(
                    "compile(): npu_cpp_path requires explicit xclbin_path "
                    "(the JIT cache does not track caller-named C++ builder "
                    "artifacts)."
                )

            if not isinstance(self.mlir_generator, Path):
                self._bind_generation_device()

            # The DDR-patch fold ABI feeds both the cache key (via _compute_cache_hash)
            # and the aiecc invocation below. Both read it from the single resolver
            # _resolve_fold_ddr_addr_offset() -> the backend's FOLDS_DDR_ADDR_OFFSET
            # class attribute, so they can never disagree.
            fold_ddr_addr_offset = self._resolve_fold_ddr_addr_offset()

            if explicit_paths:
                assert xclbin_path is not None
                # Absolutize so compile_external_kernel's `cwd=kernel_dir` doesn't
                # turn relative paths into "build/build/foo.cc" etc.
                xclbin_path = Path(xclbin_path).resolve()
                inst_path = Path(inst_path).resolve() if inst_path is not None else None
                if elf_path is not None:
                    elf_path = Path(elf_path).resolve()
                if pdi_path is not None:
                    pdi_path = Path(pdi_path).resolve()
                if npu_cpp_path is not None:
                    npu_cpp_path = Path(npu_cpp_path).resolve()
                # Per-xclbin scratch dir (mirrors aiecc's default <input>.prj
                # naming) so two siblings sharing one build/ don't clobber each
                # other's input_with_addresses.mlir / .o files.
                kernel_dir = xclbin_path.parent / f"{xclbin_path.stem}.prj"
                lock_file_path = kernel_dir / ".lock"
            else:
                cache_hash = self._compute_cache_hash()
                kernel_dir = NPU_CACHE_HOME / cache_hash
                lock_file_path = kernel_dir / ".lock"
                xclbin_path = kernel_dir / "final.xclbin"
                inst_path = None if has_dispatch else kernel_dir / "insts.bin"

            dispatch_so_path = None

            with file_lock(
                lock_file_path, timeout_seconds=COMPILE_LOCK_TIMEOUT_SECONDS
            ):
                os.makedirs(kernel_dir, exist_ok=True)

                companion_path = (
                    _manifest.resolve_dispatch_library(kernel_dir)
                    if has_dispatch
                    else inst_path
                )
                xclbin_exists = xclbin_path.exists()
                inst_exists = companion_path is not None and companion_path.exists()

                if explicit_paths:
                    build_key = self._compute_cache_hash(
                        full_elf=False,
                        emit_elf=elf_path is not None,
                        work_dir=kernel_dir,
                    )
                    dispatch_library = companion_path if has_dispatch else None
                    outputs = {
                        role: Path(p)
                        for role, p in (
                            ("xclbin", xclbin_path),
                            ("insts", inst_path),
                            ("elf", elf_path),
                            ("pdi", pdi_path),
                            ("npu_cpp", npu_cpp_path),
                        )
                        if p is not None
                    }
                    if self._reuse_explicit_outputs(
                        kernel_dir,
                        build_key,
                        (
                            {**outputs, "dispatch_library": dispatch_library}
                            if has_dispatch
                            else outputs
                        ),
                        shared=not has_dispatch,
                    ):
                        self._record_artifacts(
                            kernel_dir,
                            xclbin=xclbin_path,
                            insts=inst_path,
                            elf=Path(elf_path) if elf_path is not None else None,
                            dispatch_library=dispatch_library,
                        )
                        return xclbin_path, inst_path

                if (
                    not explicit_paths
                    and self.use_cache
                    and self._serve_cached_full_elf(
                        kernel_dir, kernel_dir / "design.elf"
                    )
                ):
                    self.full_elf = True
                    self._inferred_full_elf = True
                    return kernel_dir / "design.elf", None

                if (
                    not explicit_paths
                    and self.use_cache
                    and xclbin_exists
                    and (inst_exists or has_dispatch)
                ):
                    if not _manifest.is_valid(kernel_dir):
                        # A recorded input moved.  The directory holds nested caches
                        # of its own -- compile_external_kernel skips any .o that is
                        # already present -- so a stale entry has to be cleared, not
                        # merely rebuilt over.
                        logger.debug(
                            "Inputs changed for '%s'; discarding cache entry",
                            self.generator_name,
                        )
                        _cleanup_failed_compilation(kernel_dir)
                        xclbin_exists = inst_exists = False
                    elif not all(
                        (
                            _manifest.resolve_entry_dispatch_library(kernel_dir, name)
                            is not None
                            if has_dispatch
                            else (
                                kernel_dir / f"insts_{name.replace(':', '_')}.bin"
                            ).exists()
                        )
                        for name in _manifest.resolve_entries(kernel_dir)
                    ):
                        logger.debug(
                            "An entry's instruction stream or dispatch library is "
                            "missing for '%s'; rebuilding",
                            self.generator_name,
                        )
                        inst_exists = False

                if (
                    not explicit_paths
                    and self.use_cache
                    and xclbin_exists
                    and inst_exists
                ):
                    logger.debug(
                        "Cache hit for '%s' (hash=%s)", self.generator_name, cache_hash
                    )
                    self._record_artifacts(
                        kernel_dir,
                        xclbin=xclbin_path,
                        insts=inst_path,
                        dispatch_library=companion_path if has_dispatch else None,
                    )
                    return xclbin_path, inst_path

                if explicit_paths:
                    logger.debug(
                        "Compiling '%s' to %s (explicit paths)",
                        self.generator_name,
                        xclbin_path,
                    )
                else:
                    logger.debug(
                        "Cache miss for '%s' (hash=%s); compiling...",
                        self.generator_name,
                        cache_hash,
                    )

                try:
                    if self._infer_full_elf():
                        if explicit_paths:
                            raise ValueError(
                                self._generated_for(
                                    full_elf=False
                                ).full_elf_outputs_error
                            )
                        if has_dispatch:
                            raise NotImplementedError(
                                "DispatchTime[T] parameters in a multi-configuration "
                                "Program: it compiles to a full ELF, which bakes one "
                                "static instruction stream."
                            )
                        return self._build_full_elf(
                            kernel_dir, kernel_dir / "design.elf", build_key=None
                        )
                    generated = self._generated_for(full_elf=False)
                    external_kernels = generated.external_kernels
                    use_chess = self._resolve_use_chess(external_kernels)
                    digests: dict[str, str] = {}

                    several_entries = len(generated.entries) > 1
                    if several_entries and explicit_paths:
                        raise ValueError(
                            f"{self.generator_name!r} has several entries "
                            f"{list(generated.entries)}; they compile only into the "
                            "JIT cache."
                        )
                    compiler_options = [
                        *self.aiecc_flags,
                        *(
                            generated.entries_stream_options
                            if several_entries
                            else generated.entry_stream_options
                        ),
                    ]
                    if has_dispatch:
                        compiler_options.append("--get=npu_lowered.mlir")
                    compile_mlir_module(
                        mlir_module=generated.mlir_text,
                        # A DispatchTime[T] design's streams are its bridges'.
                        insts_path=(
                            kernel_dir / "insts_{0}.bin"
                            if several_entries and not has_dispatch
                            else inst_path
                        ),
                        xclbin_path=xclbin_path,
                        elf_path=elf_path,
                        pdi_path=pdi_path,
                        work_dir=kernel_dir,
                        use_chess=use_chess,
                        options=compiler_options or None,
                        fold_ddr_addr_offset=fold_ddr_addr_offset,
                        # One builder a sequence, dispatch_gen_<device>_<sequence>.cpp.
                        npu_cpp_path=(
                            kernel_dir
                            / (
                                "dispatch_gen_{0}.cpp"
                                if several_entries
                                else "dispatch_gen.cpp"
                            )
                            if has_dispatch
                            else npu_cpp_path
                        ),
                        npu_cpp_emit_dispatch_shim=has_dispatch,
                        device_cache_dir=self._device_cache_dir(),
                        build_link_files=functools.partial(
                            self._build_kernels,
                            kernel_dir,
                            external_kernels,
                            digests,
                            generated.devices,
                        ),
                    )

                    if several_entries and not has_dispatch:
                        assert inst_path is not None and generated.entry is not None
                        streams = [
                            kernel_dir / f"insts_{name.replace(':', '_')}.bin"
                            for name in generated.entries
                        ]
                        missing_streams = [p for p in streams if not p.exists()]
                        if missing_streams:
                            raise RuntimeError(
                                "[aiecc] Compilation appeared to succeed but did not "
                                "write the entries' instruction streams: "
                                + ", ".join(str(p) for p in missing_streams)
                            )
                        # insts.bin stays the default entry's, as for one entry.
                        shutil.copyfile(streams[0], inst_path)

                    # aiecc may exit 0 even when xclbin generation fails silently
                    # (missing xclbinutil/bootgen); verify outputs exist.
                    expected_outputs = [xclbin_path]
                    if inst_path is not None:
                        expected_outputs.append(inst_path)
                    if elf_path is not None:
                        expected_outputs.append(Path(elf_path))
                    if pdi_path is not None:
                        expected_outputs.append(Path(pdi_path))
                    if npu_cpp_path is not None:
                        expected_outputs.append(Path(npu_cpp_path))
                    missing = [p for p in expected_outputs if not p.exists()]
                    if missing:
                        raise RuntimeError(
                            "[aiecc] Compilation appeared to succeed (exit code 0) "
                            "but expected output file(s) were not created: "
                            + ", ".join(str(p) for p in missing)
                        )

                    manifest_sources = list(self.source_files)
                    # Each entry's bridge, by "device:sequence"; the default
                    # entry's is the design's.
                    entry_libraries: dict[str, Path] = {}
                    if has_dispatch:
                        entry_libraries = {
                            name: compile_dispatch_bridge(
                                kernel_dir,
                                self.dispatch_params,
                                self.dispatch_param_types,
                                entry=name,
                                add=index > 0,
                            )
                            for index, name in enumerate(
                                generated.entries if several_entries else ()
                            )
                        }
                        dispatch_so_path = (
                            entry_libraries[generated.entries[0]]
                            if several_entries
                            else compile_dispatch_bridge(
                                kernel_dir,
                                self.dispatch_params,
                                self.dispatch_param_types,
                            )
                        )
                        unbuilt = [
                            p
                            for p in (dispatch_so_path, *entry_libraries.values())
                            if not p.exists()
                        ]
                        if unbuilt:
                            raise RuntimeError(
                                "[dispatch bridge] Compilation appeared to succeed "
                                f"but {unbuilt[0]} was not created."
                            )
                        manifest_sources.append(
                            Path(config.runtime_header_path())
                            / "aie/Runtime/TxnEncoding.h"
                        )

                    # Build succeeded: record what it consumed, so the next lookup
                    # can check the real inputs instead of guessing at them.
                    _manifest.record(
                        kernel_dir,
                        external_kernels,
                        manifest_sources,
                        used_chess=use_chess,
                        dispatch_library=(
                            dispatch_so_path.name
                            if dispatch_so_path is not None
                            else None
                        ),
                        digests=digests,
                        entries=generated.entries if several_entries else (),
                        entry_dispatch_libraries={
                            name: path.name for name, path in entry_libraries.items()
                        },
                    )
                    if explicit_paths:
                        if dispatch_so_path is not None:
                            outputs["dispatch_library"] = dispatch_so_path
                        self._record_explicit_outputs(
                            kernel_dir, build_key, outputs, shared=not has_dispatch
                        )
                except Exception:
                    _cleanup_failed_compilation(kernel_dir)
                    raise

            self._record_artifacts(
                kernel_dir,
                xclbin=xclbin_path,
                insts=inst_path,
                elf=Path(elf_path) if elf_path is not None else None,
                dispatch_library=dispatch_so_path,
            )
            return xclbin_path, inst_path
        except Exception as exc:
            raise hide_internal_frames(exc)

    def _forget_inferred_full_elf(self) -> None:
        """Drop a full-ELF mode inferred for another device."""
        if (
            self._inferred_full_elf
            and not self._generated_for(full_elf=False).requires_full_elf
        ):
            self.full_elf = False
            self._inferred_full_elf = False

    def _infer_full_elf(self) -> bool:
        self._forget_inferred_full_elf()
        if self.full_elf:
            return False
        if not self._generated_for(full_elf=False).requires_full_elf:
            return False
        self.full_elf = True
        self._inferred_full_elf = True
        return True

    def _compile_full_elf(self, full_elf_path: Path | str | None) -> tuple[Path, None]:
        """Compile to a single self-contained full ELF (PDIs + TXN control code).

        With ``full_elf_path`` the ELF is written there, and rebuilt only when
        out of date; otherwise it lands in ``<NPU_CACHE_HOME>/<hash>/design.elf``.
        Sets `_elf_path`, `_full_elf_kernel_name` and `_full_elf_init_entry`
        and returns ``(elf_path, None)`` (there is no separate insts artifact).
        """
        if not isinstance(self.mlir_generator, Path):
            self._bind_generation_device()

        explicit_path = full_elf_path is not None
        build_key = None
        if explicit_path:
            assert full_elf_path is not None
            elf_path = Path(full_elf_path).resolve()
            kernel_dir = elf_path.parent / f"{elf_path.stem}.prj"
        else:
            kernel_dir = NPU_CACHE_HOME / self._compute_cache_hash()
            elf_path = kernel_dir / "design.elf"
        lock_file_path = kernel_dir / ".lock"

        with file_lock(lock_file_path, timeout_seconds=COMPILE_LOCK_TIMEOUT_SECONDS):
            os.makedirs(kernel_dir, exist_ok=True)

            if explicit_path:
                build_key = self._compute_cache_hash(full_elf=True, work_dir=kernel_dir)
                if self._reuse_explicit_outputs(
                    kernel_dir, build_key, {"full_elf": elf_path}
                ):
                    kernel_name = _manifest.resolve_full_elf_kernel(kernel_dir)
                    if kernel_name is not None:
                        self._record_artifacts(
                            kernel_dir,
                            elf=elf_path,
                            full_elf_kernel_name=kernel_name,
                            full_elf_init_entry=_manifest.resolve_full_elf_init_entry(
                                kernel_dir
                            ),
                        )
                        return elf_path, None

            if (
                not explicit_path
                and self.use_cache
                and self._serve_cached_full_elf(kernel_dir, elf_path)
            ):
                return elf_path, None

            return self._build_full_elf(kernel_dir, elf_path, build_key=build_key)

    def _serve_cached_full_elf(self, kernel_dir: Path, elf_path: Path) -> bool:
        """Take the full ELF cached at `elf_path` as this design's build.

        Args:
            kernel_dir: The cache entry, whose lock the caller holds.
            elf_path: Where the entry keeps its full ELF.

        Returns:
            Whether the entry holds a current full ELF. A stale one, or one
            without the kernel name its build recorded, is cleared for the
            rebuild.
        """
        if not elf_path.exists():
            return False
        kernel_name = _manifest.resolve_full_elf_kernel(kernel_dir)
        if kernel_name is None or not _manifest.is_valid(kernel_dir):
            logger.debug(
                "Inputs changed for '%s'; discarding full-ELF cache entry",
                self.generator_name,
            )
            _cleanup_failed_compilation(kernel_dir)
            return False
        logger.debug(
            "Full-ELF cache hit for '%s' in %s", self.generator_name, kernel_dir
        )
        self._record_artifacts(
            kernel_dir,
            elf=elf_path,
            full_elf_kernel_name=kernel_name,
            full_elf_init_entry=_manifest.resolve_full_elf_init_entry(kernel_dir),
        )
        return True

    def _build_full_elf(
        self, kernel_dir: Path, elf_path: Path, *, build_key: str | None
    ) -> tuple[Path, None]:
        """Build the full ELF at `elf_path`, under the caller's `kernel_dir` lock.

        Args:
            kernel_dir: The build's work directory.
            elf_path: Where the full ELF goes.
            build_key: The explicit-path build's key, or None for a cache entry.

        Returns:
            ``(elf_path, None)``.
        """
        # aie.iron imports this module.
        from aie.iron.device import NamedDevice

        try:
            generated = self._generated_for(full_elf=True)
            for kind in generated.devices:
                if not NamedDevice.of(kind).can_dispatch_full_elf:
                    raise ValueError(f"{kind.name} does not dispatch a full ELF.")
            external_kernels = generated.external_kernels
            use_chess = self._resolve_use_chess(external_kernels)
            digests: dict[str, str] = {}
            aiecc_options = [*self.aiecc_flags, *generated.aiecc_options]

            compile_mlir_module(
                mlir_module=generated.mlir_text,
                full_elf_path=elf_path,
                work_dir=kernel_dir,
                use_chess=use_chess,
                options=aiecc_options or None,
                device_cache_dir=self._device_cache_dir(),
                build_link_files=functools.partial(
                    self._build_kernels,
                    kernel_dir,
                    external_kernels,
                    digests,
                    generated.devices,
                ),
            )

            if not elf_path.exists():
                raise RuntimeError(
                    "[aiecc] Full-ELF compilation appeared to succeed (exit "
                    "code 0) but the expected output file was not created: "
                    f"{elf_path}"
                )

            # Resolve the option as aiecc does; the last occurrence wins.
            init = _aiecc_bool_option(aiecc_options, "reconfig-init-entry")
            kernel_name = self._parse_full_elf_kernel_name(
                kernel_dir, generated.entry, init_entry=init
            )
            init_entry = init and self._parse_full_elf_init_entry(
                kernel_dir, kernel_name
            )
            for name in generated.entries[1:]:
                self._parse_full_elf_kernel_name(kernel_dir, name)
            _manifest.record(
                kernel_dir,
                external_kernels,
                self.source_files,
                used_chess=use_chess,
                full_elf_kernel=kernel_name,
                full_elf_init_entry=init_entry,
                digests=digests,
                entries=generated.entries if len(generated.entries) > 1 else (),
            )
            if build_key is not None:
                self._record_explicit_outputs(
                    kernel_dir, build_key, {"full_elf": elf_path}
                )
        except Exception:
            _cleanup_failed_compilation(kernel_dir)
            raise

        self._record_artifacts(
            kernel_dir,
            elf=elf_path,
            full_elf_kernel_name=kernel_name,
            full_elf_init_entry=init_entry,
        )
        return elf_path, None

    def _compile_insts_only(
        self, inst_path: Path | str | None, image: Path | None = None
    ) -> tuple[None, Path | None]:
        """Lower the runtime sequence alone to an instruction stream.

        With ``inst_path`` the stream is written there, and rebuilt only when
        out of date (the work directory beside it); otherwise it lands in the JIT cache as
        ``<hash>/insts.bin``. Returns ``(None, inst_path)``: there is no image.
        With ``image``, the resolved module of the image the stream runs on,
        the stream is checked against it, and its content is part of the key.

        With ``DispatchTime[T]`` parameters there is no static stream: the
        sequence is lowered to its dispatch library alone, in the JIT cache,
        which generates the stream per call (``get_dispatch_lib_path()``), and
        ``(None, None)`` is returned.
        """
        has_dispatch = bool(self.dispatch_params)
        if not isinstance(self.mlir_generator, Path):
            self._bind_generation_device()

        check = [] if image is None else [f"--check-against-image={image}"]
        image_digest = (
            "" if image is None else hashlib.sha256(image.read_bytes()).hexdigest()
        )

        def keyed(key: str) -> str:
            if not image_digest:
                return key
            return hashlib.sha256((key + image_digest).encode()).hexdigest()[: len(key)]

        explicit_path = inst_path is not None
        cache_hash = None
        build_key = ""
        if explicit_path:
            inst_path = Path(inst_path).resolve()
            kernel_dir = inst_path.parent / f"{inst_path.stem}.prj"
        else:
            cache_hash = keyed(self._compute_cache_hash())
            kernel_dir = NPU_CACHE_HOME / cache_hash
            inst_path = kernel_dir / "insts.bin"
        lock_file_path = kernel_dir / ".lock"

        with file_lock(lock_file_path, timeout_seconds=COMPILE_LOCK_TIMEOUT_SECONDS):
            os.makedirs(kernel_dir, exist_ok=True)

            if explicit_path:
                build_key = keyed(
                    self._compute_cache_hash(full_elf=False, work_dir=kernel_dir)
                )
                if self._reuse_explicit_outputs(
                    kernel_dir, build_key, {"insts": inst_path}
                ):
                    self._record_artifacts(kernel_dir, insts=inst_path)
                    return None, inst_path

            # What the build leaves: the stream, or the library generating it.
            library = (
                _manifest.resolve_dispatch_library(kernel_dir) if has_dispatch else None
            )
            built = library is not None if has_dispatch else inst_path.exists()
            if (
                not explicit_path
                and self.use_cache
                and built
                and not _manifest.is_valid(kernel_dir)
            ):
                logger.debug(
                    "Inputs changed for '%s'; discarding insts-only cache entry",
                    self.generator_name,
                )
                _cleanup_failed_compilation(kernel_dir)

            if not explicit_path and self.use_cache and built:
                logger.debug(
                    "Insts-only cache hit for '%s' (hash=%s)",
                    self.generator_name,
                    cache_hash,
                )
                if has_dispatch:
                    self._record_artifacts(kernel_dir, dispatch_library=library)
                    return None, None
                self._record_artifacts(kernel_dir, insts=inst_path)
                return None, inst_path

            try:
                generated = self._generated_for(full_elf=False)
                if generated.requires_full_elf:
                    raise ValueError(generated.full_elf_outputs_error)
                if len(generated.entries) > 1:
                    raise ValueError(
                        f"{self.generator_name!r} has several entries "
                        f"{list(generated.entries)}; an insts_only design "
                        "lowers one runtime sequence."
                    )
                external_kernels = generated.external_kernels
                use_chess = self._resolve_use_chess(external_kernels)
                digests: dict[str, str] = {}

                compile_mlir_module(
                    mlir_module=generated.mlir_text,
                    insts_path=None if has_dispatch else inst_path,
                    work_dir=kernel_dir,
                    use_chess=use_chess,
                    fold_ddr_addr_offset=self._resolve_fold_ddr_addr_offset(),
                    options=[
                        *self.aiecc_flags,
                        *generated.entry_stream_options,
                        *check,
                        *(["--get=npu_lowered.mlir"] if has_dispatch else []),
                    ]
                    or None,
                    # A DispatchTime[T] design's stream is its bridge's, per call.
                    npu_cpp_path=(
                        kernel_dir / "dispatch_gen.cpp" if has_dispatch else None
                    ),
                    npu_cpp_emit_dispatch_shim=has_dispatch,
                    device_cache_dir=self._device_cache_dir(),
                    # The stream addresses the buffers where the image's build
                    # placed them, and that placement reserves each bank's
                    # kernel data, which only the built objects show.
                    build_link_files=functools.partial(
                        self._build_kernels,
                        kernel_dir,
                        external_kernels,
                        digests,
                        generated.devices,
                    ),
                )
                sources = list(self.source_files)
                if has_dispatch:
                    library = compile_dispatch_bridge(
                        kernel_dir, self.dispatch_params, self.dispatch_param_types
                    )
                    sources.append(
                        Path(config.runtime_header_path()) / "aie/Runtime/TxnEncoding.h"
                    )
                made = library if has_dispatch else inst_path
                if made is None or not made.exists():
                    raise RuntimeError(
                        "[aiecc] Instructions-only compilation appeared to "
                        "succeed (exit code 0) but the expected output file was "
                        f"not created: {made}"
                    )
                _manifest.record(
                    kernel_dir,
                    external_kernels,
                    sources,
                    used_chess=use_chess,
                    dispatch_library=(
                        library.name if has_dispatch and library is not None else None
                    ),
                    digests=digests,
                )
                if explicit_path:
                    self._record_explicit_outputs(
                        kernel_dir, build_key, {"insts": inst_path}
                    )
            except Exception:
                _cleanup_failed_compilation(kernel_dir)
                raise

        if has_dispatch:
            self._record_artifacts(kernel_dir, dispatch_library=library)
            return None, None
        self._record_artifacts(kernel_dir, insts=inst_path)
        return None, inst_path

    def _record_artifacts(
        self,
        kernel_dir: Path,
        *,
        xclbin: Path | None = None,
        insts: Path | None = None,
        elf: Path | None = None,
        dispatch_library: Path | None = None,
        full_elf_kernel_name: str | None = None,
        full_elf_init_entry: bool = False,
    ) -> None:
        self._kernel_dir = kernel_dir
        self._xclbin_path = xclbin
        self._inst_path = insts
        self._elf_path = elf
        self._dispatch_lib_path = dispatch_library
        self._full_elf_kernel_name = full_elf_kernel_name
        self._full_elf_init_entry = full_elf_init_entry
        vars(self).pop("expected_tensor_sizes", None)
        self._entry_tensor_sizes.clear()

    @functools.cached_property
    def expected_tensor_sizes(self) -> list[int] | None:
        """Each host tensor's footprint in bits, from the compiled design.

        In ``aie.runtime_sequence`` order; None before ``compile()`` or where
        ``parse_dma_sizes`` cannot tell. Read when first asked, not at every
        compile or cache hit: parsing the lowered module costs more than the
        hit.
        """
        if self._kernel_dir is None:
            return None
        return parse_dma_sizes(self._kernel_dir, self._dispatched_entry(None))

    def _build_kernels(
        self,
        kernel_dir: Path,
        external_kernels: list,
        digests: dict[str, str],
        devices: tuple = (),
    ) -> None:
        """Build the design's kernels' objects into `kernel_dir`.

        Args:
            kernel_dir: The directory aiecc links the objects from.
            external_kernels: The design's `ExternalFunction` kernels.
            digests: The build's input digests, shared with its manifest.
            devices: The design's `aie.device` kinds, whose architecture the
                kernels target when no device is bound.
        """
        # aie.utils imports this module before it defines this name.
        from aie.utils import get_current_device

        device = get_current_device(probe_runtime=False)
        if device is None and devices:
            device = devices[0]
        target_arch = resolve_target_arch(device)
        compile_external_kernels(
            external_kernels,
            kernel_dir,
            target_arch,
            include_dirs=self.include_paths,
            # aiecc's LUT bank check reads IR that only the kernel compile can
            # preserve, so asking for the check is what turns it on. Deriving
            # it here keeps the two from disagreeing, and aiecc_flags is
            # already in the cache key.
            embed_bitcode=_check_lut_banks_enabled(self.aiecc_flags),
            object_cache=self._kernel_object_cache(digests),
        )
        _copy_object_files(self.object_files, kernel_dir)

    def _resolve_use_chess(self, external_kernels: list) -> bool:
        """Return whether to drive aiecc with the Chess front-end.

        All ``ExternalFunction`` kernels in one design must agree on the
        toolchain -- aiecc invokes a single front-end per compile.
        """
        chess_uses = {getattr(f, "_use_chess", False) for f in external_kernels}
        if len(chess_uses) > 1:
            chess_funcs = [f._name for f in external_kernels if f._use_chess]
            peano_funcs = [f._name for f in external_kernels if not f._use_chess]
            raise RuntimeError(
                "Mixed peano + chess ExternalFunctions in one "
                f"@iron.jit design ({self.generator_name!r}): "
                f"chess={chess_funcs}, peano={peano_funcs}.  aiecc can only "
                "invoke one front-end per compile; pick one toolchain "
                "consistently across all kernels.* helper calls in this design."
            )
        return chess_uses == {True}

    @staticmethod
    def _parse_full_elf_init_entry(kernel_dir: Path, kernel_name: str) -> bool:
        """Return whether the ELF has a ``reconfig_init`` entry for ``kernel_name``'s device."""
        name = f"{kernel_name.partition(':')[0]}:reconfig_init"
        config = json.loads((kernel_dir / "full_elf_config.json").read_text())
        names = (
            f"{kernel['name']}:{instance['id']}"
            for kernel in config["xrt-kernels"]
            for instance in kernel["instance"]
        )
        return name in names

    @staticmethod
    def _parse_full_elf_kernel_name(
        kernel_dir: Path, expected: str | None = None, init_entry: bool = False
    ) -> str:
        """Return the ``"<device>:<sequence>"`` XRT kernel name for the full ELF.

        The full-ELF runtime addresses the kernel by the device symbol name and
        runtime-sequence symbol name (e.g. ``main:sequence``). Both are read from
        ``full_elf_config.json``, the config aiecc assembles the ELF from, so the
        name is one the ELF actually holds. The build records it in the cache
        manifest, so a cache hit needs no MLIR. With ``init_entry``, picking the
        first sequence skips the ``reconfig_init`` entry aiecc added.
        """
        config_path = kernel_dir / "full_elf_config.json"
        config = json.loads(config_path.read_text())
        available = []
        for kernel in config["xrt-kernels"]:
            for instance in kernel["instance"]:
                name = f"{kernel['name']}:{instance['id']}"
                available.append(name)
                if (
                    expected is None
                    and init_entry
                    and instance["id"] == "reconfig_init"
                ):
                    continue
                if expected is None or name == expected:
                    return name
        if expected is not None:
            raise RuntimeError(
                f"{config_path} does not contain entry {expected!r}; "
                f"found {available}."
            )
        raise RuntimeError(f"{config_path} names no runtime sequence.")

    def _dispatched_entry(self, entry: str | None) -> str | None:
        """Return the ``"device:sequence"`` a call naming ``entry`` runs.

        Args:
            entry: The entry the call names, or None for the default entry.

        Returns:
            The qualified entry, or None for a one-entry xclbin build, whose
            sequence the build alone holds.
        """
        if entry is not None:
            return self._qualified_entry(entry)
        assert self._kernel_dir is not None, "compile() runs first"
        entries = _manifest.resolve_entries(self._kernel_dir)
        return self._full_elf_kernel_name or (entries[0] if entries else None)

    def _qualified_entry(self, entry: str) -> str:
        """Return the last build's ``"device:sequence"`` entry named ``entry``.

        Args:
            entry: An entry's ``"device:sequence"`` name, or its sequence name
                when no other entry shares it.

        Raises:
            ValueError: The build has no entry runtime named ``entry``, or
                several entries' sequences are named ``entry``.
        """
        assert self._kernel_dir is not None, "compile() runs first"
        names = _manifest.resolve_entries(self._kernel_dir)
        if entry in names:
            return entry
        matches = [name for name in names if name.partition(":")[2] == entry]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(
                f"{self.generator_name!r} has several entries named {entry!r}: "
                f"name one of {matches}."
            )
        raise ValueError(
            f"{self.generator_name!r} has no entry {entry!r}: "
            + (
                f"its entries are {list(names)}."
                if names
                else "it has one entry; give its Program a list of Runtimes "
                "to dispatch several by name."
            )
        )

    def entry_kernel_name(self, entry: str) -> str:
        """Return the full ELF's ``"device:sequence"`` kernel of the entry runtime ``entry``.

        Args:
            entry: One of the Program's entry runtimes, by ``"device:sequence"``
                or, when no other entry shares it, by sequence name.

        Returns:
            The kernel the last ``compile()``'s full ELF runs it as.

        Raises:
            ValueError: The build has no entry runtime named ``entry``, or
                several.
        """
        assert self._kernel_dir is not None, "compile() runs first"
        return self._parse_full_elf_kernel_name(
            self._kernel_dir, self._qualified_entry(entry)
        )

    def entry_insts_path(self, entry: str) -> Path:
        """Return the instruction stream of the entry runtime ``entry`` beside the xclbin.

        Args:
            entry: One of the Program's entry runtimes, by ``"device:sequence"``
                or, when no other entry shares it, by sequence name.

        Returns:
            Its ``insts_<device>_<sequence>.bin`` from the last ``compile()``.

        Raises:
            ValueError: The build has no entry runtime named ``entry``, or
                several.
        """
        assert self._kernel_dir is not None, "compile() runs first"
        qualified = self._qualified_entry(entry)
        return self._kernel_dir / f"insts_{qualified.replace(':', '_')}.bin"

    @property
    def entries(self) -> tuple[str, ...]:
        """The last ``compile()``'s entry runtimes, each ``"device:sequence"``, the default first; empty for one entry."""
        assert self._kernel_dir is not None, "compile() runs first"
        return _manifest.resolve_entries(self._kernel_dir)

    def entry_dispatch_lib_path(self, entry: str) -> Path:
        """Return the dispatch library of the entry runtime ``entry`` of a design with ``DispatchTime[T]`` parameters.

        Each entry's sequence is its own builder: the library generates that
        stream per call from the design's dispatch parameters, as
        ``get_dispatch_lib_path()`` the default entry's.

        Args:
            entry: One of the Program's entry runtimes, by ``"device:sequence"``
                or, when no other entry shares it, by sequence name.

        Returns:
            Its library from the last ``compile()``.

        Raises:
            ValueError: The build has no entry runtime named ``entry``, or
                several, or the design takes no ``DispatchTime[T]`` parameter.
        """
        assert self._kernel_dir is not None, "compile() runs first"
        qualified = self._qualified_entry(entry)
        path = _manifest.resolve_entry_dispatch_library(self._kernel_dir, qualified)
        if path is None:
            raise ValueError(
                f"{self.generator_name!r} built no dispatch library for entry "
                f"{qualified!r}: it takes no DispatchTime[T] parameter."
            )
        return path

    def entry_tensor_sizes(self, entry: str) -> list[int] | None:
        """Return each host tensor's footprint in bits for the entry runtime ``entry``.

        Entries take identical arguments as written, but tracing appends
        operands per configuration, so each entry's lowered signature is read.

        Args:
            entry: One of the Program's entry runtimes, by ``"device:sequence"``
                or, when no other entry shares it, by sequence name.

        Returns:
            Its footprints in ``aie.runtime_sequence`` order from the last
            ``compile()``; None before ``compile()`` or where
            ``parse_dma_sizes`` cannot tell.

        Raises:
            ValueError: The build has no entry runtime named ``entry``, or
                several.
        """
        if self._kernel_dir is None:
            return None
        qualified = self._qualified_entry(entry)
        if qualified not in self._entry_tensor_sizes:
            self._entry_tensor_sizes[qualified] = parse_dma_sizes(
                self._kernel_dir, qualified
            )
        return self._entry_tensor_sizes[qualified]

    def get_artifacts(self) -> tuple[Path, Path] | None:
        """Return cached artifact paths without recompiling, or ``None``."""
        if self._xclbin_path is None or self._inst_path is None:
            return None
        return self._xclbin_path, self._inst_path

    def get_cache_entry(self) -> "CacheEntry | None":
        """Everything the last ``compile()`` left in its directory, by path.

        One accessor for the whole entry, whether it sits in the JIT cache
        (``<NPU_CACHE_HOME>/<hash>/``) or beside caller-supplied outputs
        (``<stem>.prj/``): the image (xclbin, or full ELF and its kernel name), its
        instructions, the PDIs, the kernel objects, the manifest, and the
        two graph outputs aiecc writes into the work directory when asked
        for them -- ``params.txt`` (``--get-scratchpad-parameters``) and
        ``input_with_addresses.mlir`` (``--get-input-with-addresses``).
        A caller that keeps its own record of what it built refers to these
        rather than re-deriving the directory layout. ``None`` before the
        first compile.
        """
        if self._kernel_dir is None:
            return None
        directory = Path(self._kernel_dir)

        def present(path: Path | None) -> Path | None:
            return path if path is not None and Path(path).exists() else None

        return CacheEntry(
            directory=directory,
            xclbin=present(self._xclbin_path),
            insts=present(self._inst_path),
            elf=present(self._elf_path),
            full_elf_kernel=self._full_elf_kernel_name,
            pdis=tuple(self.get_pdi_paths()),
            params=present(directory / "params.txt"),
            lowered_mlir=present(directory / "input_with_addresses.mlir"),
            objects=tuple(sorted(directory.glob("*.o"))),
            manifest=present(directory / _manifest.MANIFEST_NAME),
            dispatch_library=present(self._dispatch_lib_path),
        )

    def get_dispatch_lib_path(self) -> Path | None:
        """Return the immutable dispatch library selected by the last compile().

        ``None`` if this design has no ``DispatchTime[T]`` parameters, or if
        it hasn't been compiled yet.
        """
        return self._dispatch_lib_path

    def get_pdi_paths(self) -> list[Path]:
        """Return every cache-directory PDI aiecc emitted, sorted by name.

        In default cache mode aiecc names each PDI after its ``aie.device``
        symbol in the compiled MLIR (``<device>.pdi``) and writes it into the
        work dir alongside the xclbin.  A single-device design yields one PDI;
        a multi-device design yields one per ``aie.device``.

        This is *not* a "PDI for the most recent compile" accessor: a
        ``compile(pdi_path=...)`` call writes the PDI to that caller-supplied
        path (outside ``kernel_dir``), so use the path you passed rather than
        this method.  Returns ``[]`` if no compile has happened yet or no PDI
        is present.
        """
        if self._kernel_dir is None:
            return []
        return sorted(self._kernel_dir.glob("*.pdi"))

    def get_pdi_path(self, device_name: str | None = None) -> Path | None:
        """Return one cache-directory PDI, or ``None`` if none is present.

        Convenience wrapper over `get_pdi_paths` for the common
        single-device case.  aiecc names each PDI after its ``aie.device``
        symbol (``<device>.pdi``); IRON's ``@iron.jit`` path uses ``main`` so
        it lands as ``main.pdi``, but a raw ``.mlir`` ``Path`` generator can
        use any name, so this finds the PDI regardless of the device name.

        Args:
            device_name: For a multi-device design, the ``aie.device`` symbol
                whose PDI you want (i.e. ``<device_name>.pdi``).  Leave as
                ``None`` for a single-device design.

        Returns:
            The matching PDI, the sole PDI when there's exactly one, or
            ``None`` when there is no PDI (or the named one is absent).  When
            several PDIs exist and ``device_name`` is not given, returns the
            first by name and leaves the rest to `get_pdi_paths`.
        """
        pdis = self.get_pdi_paths()
        if not pdis:
            return None
        if device_name is not None:
            target = self._kernel_dir / f"{device_name}.pdi"  # type: ignore[operator]
            return target if target in pdis else None
        return pdis[0]

    def split_runtime_args(
        self, runtime_args: tuple, runtime_kwargs: dict[str, Any]
    ) -> tuple[list, dict[str, Any]]:
        """Split ``runtime_args``/``runtime_kwargs`` into tensor list and scalar dict.

        Uses the ``In``/``Out``/``InOut`` annotation order from the generator
        signature.  Positional ``runtime_args`` are consumed left-to-right to
        fill tensor params (in signature order), then scalar params.

        ``Kernel`` and ``ExternalFunction`` instances are compile-time-only
        objects resolved at link time; they are silently filtered out and
        never forwarded to the NPU kernel as runtime arguments.

        Returns:
            ``(tensor_args, scalar_kwargs)``
        """
        from aie.iron.kernel import Kernel

        if not callable(self.mlir_generator):
            # Static .mlir file: pass everything through as tensors,
            # but still filter compile-time-only kernel objects.
            filtered = [a for a in runtime_args if not isinstance(a, Kernel)]
            return filtered, runtime_kwargs

        tensor_args = []
        scalar_kwargs = dict(runtime_kwargs)
        overridden = set(scalar_kwargs) & set(self.bound_dispatch_params)
        if overridden:
            raise TypeError(
                f"DispatchTime parameter(s) {sorted(overridden)} are specialized; "
                "use specialize() to create a design with different constants."
            )

        assert self.declaration is not None
        sig = self.declaration.signature
        tensors = set(self.tensor_params)
        assert sig is not None
        params = [
            (name, p)
            for name, p in sig.parameters.items()
            if name not in self.compile_params
        ]

        # Walk the non-compile parameters in order, consuming positional args.
        # Kernel/ExternalFunction instances are compile-time only; skip them
        # in the positional stream so they never land in tensor_args or
        # scalar_kwargs.
        def _next_non_kernel(it):
            while True:
                val = next(it)
                if not isinstance(val, Kernel):
                    return val

        pos_iter = iter(runtime_args)
        for name, param in params:
            if param.kind is inspect.Parameter.VAR_POSITIONAL:
                # The variadic tensor list takes every positional left over.
                tensor_args.extend(a for a in pos_iter if not isinstance(a, Kernel))
                continue
            positional = param.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            try:
                value = (
                    _next_non_kernel(pos_iter)
                    if positional
                    else inspect.Parameter.empty
                )
            except StopIteration:
                value = inspect.Parameter.empty
            if value is not inspect.Parameter.empty:
                if name in scalar_kwargs:
                    raise TypeError(f"Multiple values for argument {name!r}.")
                if name in tensors:
                    tensor_args.append(value)
                else:
                    scalar_kwargs[name] = value
                continue
            if name in tensors:
                if name in scalar_kwargs:
                    tensor_args.append(scalar_kwargs.pop(name))
            elif (
                name not in scalar_kwargs
                and name in self.dispatch_params
                and param.default is not inspect.Parameter.empty
            ):
                scalar_kwargs[name] = param.default

        try:
            _next_non_kernel(pos_iter)
        except StopIteration:
            pass
        else:
            raise TypeError(
                f"{self.generator_name!r} received too many positional arguments; "
                "keyword-only and specialized parameters cannot be passed positionally."
            )

        return tensor_args, scalar_kwargs

    def generate_mlir(self):
        """Generate and return the MLIR module without compiling to xclbin.

        Useful for inspecting generated MLIR, debugging, or offline analysis.
        Binds an available runtime-detected device before generation so
        target-sensitive builders and the generation cache see the same device.

        Returns:
            The generated ``mlir.ir.Module``.
        """
        from aie.iron.kernel import ExternalFunction

        self._infer_full_elf()
        generated = self._generated
        # Registered as a build would find them, for compile_mlir_module(device=).
        ExternalFunction._instances.update(generated.external_kernels)
        with mlir_mod_ctx():  # pyright: ignore[reportGeneralTypeIssues]
            return _Module.parse(generated.mlir_text)

    def validate_tensor_args(
        self,
        tensor_args: list,
        *,
        num_host_bos: int | None = None,
        implicit_tensor_count: int = 0,
        entry: str | None = None,
    ) -> None:
        """Validate that *tensor_args* cover the bits the compiled kernel expects.

        Compared in bits, not elements: a host buffer and the design's memref
        cover the same bits but need not divide them the same way, so a block
        type compares equal rather than off by nine.

        Compares each tensor's footprint against the static memref capacity
        in the compiled ``aie.runtime_sequence`` signature. Dispatch scalars
        are skipped when parsing that signature; partial or repeated transfers
        do not change the underlying host-buffer allocation contract.

        Zero-sized entries are skipped.

        ``implicit_tensor_count`` accounts for trailing trace/control buffers
        supplied by the runtime, not the caller. ``num_host_bos`` preserves count
        validation on an in-process kernel-cache hit without recompiling.

        No-op when expected sizes are unavailable (e.g. offline compilation
        or when ``input_with_addresses.mlir`` was not produced), unless
        ``num_host_bos`` is known. ``entry`` names the entry runtime the call
        dispatches, whose lowered signature is checked; None checks the
        default entry's.
        """
        expected_sizes = (
            self.expected_tensor_sizes
            if entry is None
            else self.entry_tensor_sizes(entry)
        )
        if num_host_bos is None and expected_sizes is not None:
            num_host_bos = len(expected_sizes)
        if num_host_bos is not None:
            expected_count = num_host_bos - implicit_tensor_count
            if len(tensor_args) != expected_count:
                raise RuntimeError(
                    f"Design {self.generator_name!r} expects {expected_count} "
                    f"tensor argument(s), but received {len(tensor_args)} "
                    f"({implicit_tensor_count} buffer(s) supplied by the runtime)."
                )
        if expected_sizes is None:
            return
        import numpy as np

        for i, (tensor, expected) in enumerate(zip(tensor_args, expected_sizes)):
            if expected == 0:
                continue
            try:
                # dtype and shape rather than asarray(tensor): a device tensor
                # would sync itself back to the host just to be measured, and a
                # TensorRegion has no host data to convert.
                itemsize = np.dtype(tensor.dtype).itemsize
                actual = math.prod(tensor.shape) * itemsize * 8
            except (TypeError, ValueError, AttributeError):
                # Non-array-like tensor argument (e.g. a scalar passed by mistake);
                # skip rather than raise so the kernel call surfaces the real
                # type error.
                continue
            if actual != expected:
                param_name = self._tensor_arg_name(i)
                raise RuntimeError(
                    f"Tensor argument {param_name!r} covers {actual // 8} bytes "
                    f"but the kernel was compiled for {expected // 8}.\n"
                    f"CompileTime[T] parameters used at compile time: "
                    f"{self.compile_kwargs!r}"
                )

    def _tensor_arg_name(self, i: int) -> str:
        """Name the ``i``-th positional tensor: a parameter, or an entry of the variadic list."""
        variadic = self.variadic_tensor_param
        named = [n for n in self.tensor_params if n != variadic]
        if i < len(named):
            return named[i]
        return f"{variadic}[{i - len(named)}]" if variadic else f"arg[{i}]"

    def to_json(self) -> str:
        """Serialise the non-callable parts of this design to JSON.

        The generator callable itself cannot be serialised; callers must
        supply it back to ``from_json``.

        Note:
            The on-the-wire format is internal to ``CompilableDesign``;
            ``compile_kwargs`` are encoded as ``[type, value]`` pairs (not a
            dict).  Do not treat the output as a stable public schema.
        """
        data = {
            "generator_name": self.generator_name,
            "use_cache": self.use_cache,
            "compile_kwargs": {
                k: _encode_kwarg(v) for k, v in self.compile_kwargs.items()
            },
            "compile_flags": self.compile_flags,
            "source_files": [sf.as_posix() for sf in self.source_files],
            "include_paths": [p.as_posix() for p in self.include_paths],
            "aiecc_flags": self.aiecc_flags,
            "object_files": [of.as_posix() for of in self.object_files],
            # Only a requested full-ELF mode: an inferred one is re-derived for
            # the device the restored design compiles for.
            "full_elf": self.full_elf_requested,
            "insts_only": self.insts_only,
            "cache_hash": self._compute_cache_hash(),
        }
        return json.dumps(data)

    @classmethod
    def from_json(
        cls, json_str: str, generator: Callable | None = None
    ) -> CompilableDesign:
        """Deserialise a ``CompilableDesign`` from JSON.

        Args:
            json_str: JSON string produced by ``to_json()``.
            generator: The original callable (required unless ``mlir_generator``
                is a ``.mlir`` file path encoded in the JSON).

        Note:
            ``compile_kwargs`` values for the types ``int``, ``float``,
            ``str``, and ``bool`` are round-tripped exactly.  Values of other
            types are stored as strings and decoded as strings.
        """
        data = json.loads(json_str)
        if generator is None:
            raise ValueError(
                "generator must be supplied to CompilableDesign.from_json() "
                "because callables cannot be serialised."
            )
        return cls(
            mlir_generator=generator,
            use_cache=data.get("use_cache", True),
            compile_kwargs={
                k: _decode_kwarg(v) for k, v in data.get("compile_kwargs", {}).items()
            },
            compile_flags=data.get("compile_flags", []),
            source_files=data.get("source_files", []),
            include_paths=data.get("include_paths", []),
            aiecc_flags=data.get("aiecc_flags", []),
            object_files=data.get("object_files", []),
            full_elf=data.get("full_elf", False),
            insts_only=data.get("insts_only", False),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @property
    def generator_name(self) -> str:
        """Human-readable name for the generator (function name or .mlir path)."""
        if isinstance(self.mlir_generator, Path):
            return str(self.mlir_generator)
        return getattr(self.mlir_generator, "__name__", repr(self.mlir_generator))

    @property
    def recipe_hash(self) -> str:
        """Hash of the design recipe: generator + CompileTime[T] kwargs + flags.

        Identifies the target-independent design recipe. Device-specialized
        MLIR also depends on the bound device.
        """
        return _compute_recipe_hash(
            self.mlir_generator,
            self.compile_kwargs,
            self.aiecc_flags,
            self.compile_flags,
            self.full_elf,
            self.include_paths,
            self.insts_only,
        )

    @staticmethod
    def _resolve_fold_ddr_addr_offset() -> bool:
        """Active backend's DDR-patch fold ABI.

        See `aie.utils.npu_runtime_folds_ddr_addr_offset`. Kept in one
        place, and resolved from the backend's ``FOLDS_DDR_ADDR_OFFSET`` class
        attribute, so the cache key and the aiecc invocation always agree on
        whether ``insts.bin`` is folded.
        """
        from aie.utils import npu_runtime_folds_ddr_addr_offset

        return npu_runtime_folds_ddr_addr_offset()

    @property
    def artifact_hash(self) -> str:
        """Hash of the build environment: source/object content + tool mtimes + device.

        Changes whenever a kernel ``.cc``, an ``.o``, Peano, aiecc, the
        packaging tool, or the target device changes; identifies the *with what* of compilation.
        """
        return _compute_artifact_hash(
            self.mlir_generator,
            self.source_files,
            self.object_files,
            self._resolve_fold_ddr_addr_offset(),
            bool(self.dispatch_params),
            self.full_elf,
            self.insts_only,
            self.aiecc_flags,
        )

    def _compute_cache_hash(
        self,
        *,
        full_elf: bool | None = None,
        emit_elf: bool = False,
        work_dir: Path | None = None,
    ) -> str:
        return _compute_hash(
            self.mlir_generator,
            self.compile_kwargs,
            self.source_files,
            self.object_files,
            self.aiecc_flags,
            self.compile_flags,
            self.full_elf_requested if full_elf is None else full_elf,
            self._resolve_fold_ddr_addr_offset(),
            bool(self.dispatch_params),
            self.include_paths,
            self.insts_only,
            emit_elf,
            work_dir,
        )

    def _reuse_explicit_outputs(
        self,
        kernel_dir: Path,
        build_key: str,
        outputs: Mapping[str, Path | None],
        *,
        shared: bool = True,
    ) -> bool:
        """Return True if ``outputs`` are what the build ``build_key`` wrote.

        ``outputs`` maps each output's role to its path. When they are not
        current in place, a ``shared`` build is fetched from the build cache
        if it holds ``build_key``. Otherwise ready ``kernel_dir`` for a
        rebuild. Its objects are reused by the kernel compile, so once a
        recorded input has changed they are cleared, exactly as a stale cache
        entry is.
        """
        paths = list(outputs.values())
        if (
            self.use_cache
            and None not in paths
            and _manifest.outputs_current(
                kernel_dir, build_key, [p for p in paths if p is not None]
            )
        ):
            logger.debug(
                "Outputs of '%s' in %s are current; not recompiling",
                self.generator_name,
                kernel_dir,
            )
            return True
        _manifest.forget_outputs(kernel_dir)
        build_cache = self._build_cache()
        if (
            shared
            and build_cache is not None
            and None not in paths
            and build_cache.fetch(
                build_key,
                kernel_dir,
                {role: p for role, p in outputs.items() if p is not None},
            )
        ):
            return True
        if not self.use_cache or not _manifest.is_valid(kernel_dir):
            _cleanup_failed_compilation(kernel_dir)
        return False

    def _record_explicit_outputs(
        self,
        kernel_dir: Path,
        build_key: str,
        outputs: Mapping[str, Path],
        *,
        shared: bool = True,
    ) -> None:
        """Record that ``build_key`` wrote ``outputs``, and keep a ``shared`` build."""
        _manifest.record_outputs(kernel_dir, build_key, list(outputs.values()))
        build_cache = self._build_cache()
        if shared and build_cache is not None:
            build_cache.store(build_key, kernel_dir, dict(outputs))

    def _kernel_object_cache(
        self, digests: dict[str, str] | None = None
    ) -> KernelObjectCache | None:
        """Share compiled kernel objects across designs unless caching is off.

        Args:
            digests: The build's input digests, shared with its design manifest.

        Returns:
            The store, or None with caching off.
        """
        if not self.use_cache:
            return None
        return KernelObjectCache(
            NPU_CACHE_HOME / "objects", COMPILE_LOCK_TIMEOUT_SECONDS, digests
        )

    def _build_cache(self) -> BuildCache | None:
        """Share explicit-path builds across output paths unless caching is off."""
        if not self.use_cache:
            return None
        return BuildCache(NPU_CACHE_HOME / "builds", COMPILE_LOCK_TIMEOUT_SECONDS)

    def _device_cache_dir(self) -> Path | None:
        """Share each device's compiled cores across designs unless caching is off."""
        return NPU_CACHE_HOME / "devices" if self.use_cache else None

    def _bind_generation_device(self):
        """Bind an available runtime device before target-sensitive work."""
        if isinstance(self.mlir_generator, Path):
            return None

        try:
            from aie.utils import ensure_current_device

            return ensure_current_device()
        except (ImportError, RuntimeError, AttributeError, ValueError, TypeError):
            return None

    def _generation_cache_key(self, *, full_elf: bool = False) -> tuple:
        """Return the identity that affects cached MLIR generation.

        Static ``.mlir`` files key on their path. Python generators key on the
        explicitly bound device and the full-ELF flag (full-ELF may generate
        an implicit ``aiex.npu.load_pdi``; the standard path does not).
        """
        if isinstance(self.mlir_generator, Path):
            return ("path", str(self.mlir_generator))

        try:
            from aie.utils import get_current_device

            device = get_current_device(probe_runtime=False)
        except (ImportError, RuntimeError, AttributeError, ValueError, TypeError):
            device = None

        # The recipe rides along: mutable inputs the key now covers can move
        # between two compiles of this same object, and the cached MLIR must
        # regenerate with them rather than serve the previous contents.
        return ("device", full_elf) + _device_identity_key(device) + (self.recipe_hash,)

    def _generated_for(self, *, full_elf: bool) -> _GeneratedDesign:
        """Return the cached generated design for the given mode."""
        with _GENERATION_LOCK:
            self._bind_generation_device()
            key = self._generation_cache_key(full_elf=full_elf)
            generated = self._generated_cache.get(key)
            if generated is None:
                generated = self._generate_uncached(full_elf=full_elf)
                self._generated_cache[key] = generated
            return generated

    @property
    def _generated(self) -> _GeneratedDesign:
        """Return the cached generated design for the active device."""
        return self._generated_for(full_elf=self.full_elf)

    def _generate_uncached(self, *, full_elf: bool = False) -> _GeneratedDesign:
        """Run the generator and collect generated MLIR text and external kernels."""
        from aie.iron.kernel import ExternalFunction

        if isinstance(self.mlir_generator, Path):
            # Static .mlir file: text already on disk; no kernels to collect.
            mlir_text = self.mlir_generator.read_text(encoding="utf-8")
            with mlir_mod_ctx():  # pyright: ignore[reportGeneralTypeIssues]
                return _GeneratedDesign.from_module(
                    _Module.parse(mlir_text), mlir_text, []
                )

        # Guard 2-B is checked here, not in __init__: an unknown key cannot
        # generate at all, and leaving it be keeps to_json() able to round-trip
        # whatever a caller put in compile_kwargs.
        known_params = (
            set(self.compile_params)
            | set(self.tensor_params)
            | set(self.dispatch_params)
            | set(self.scalar_params)
        )
        unknown_keys = set(self.compile_kwargs.keys()) - known_params
        if unknown_keys:
            raise TypeError(
                f"CompilableDesign for {self.generator_name!r}: "
                f"compile_kwargs contains key(s) not in the generator signature: "
                f"{unknown_keys}.\n"
                f"  Valid CompileTime[T] params are: {self.compile_params}."
            )

        assert self.declaration is not None
        sig = self.declaration.signature
        assert sig is not None
        compile_only_params = {
            name: p.replace(kind=inspect.Parameter.KEYWORD_ONLY)
            for name, p in sig.parameters.items()
            if name in self.compile_params
        }
        compile_only_sig = inspect.Signature(
            parameters=list(compile_only_params.values())
        )
        try:
            compile_only_sig.bind(
                **{
                    k: v
                    for k, v in self.compile_kwargs.items()
                    if k not in self.tensor_params
                }
            )
        except TypeError as exc:
            raise TypeError(
                f"CompilableDesign for '{self.generator_name}': "
                f"compile_kwargs do not match CompileTime[T] parameters — {exc}"
            ) from exc

        _tensor_placeholders: dict[str, _TensorPlaceholder | tuple[()]] = {
            name: _TensorPlaceholder(name) for name in self.tensor_params
        }
        if self.variadic_tensor_param is not None:
            _tensor_placeholders[self.variadic_tensor_param] = ()
        from .markers import _DispatchParameter

        dispatch_owner = object()
        _dispatch_placeholders = {}
        for position, (name, dtype) in enumerate(
            zip(self.dispatch_params, self.dispatch_param_types)
        ):
            assert dtype is not None
            _dispatch_placeholders[name] = _DispatchParameter(
                name, dtype, position, dispatch_owner
            )
        _gen_call_kwargs = {
            **_tensor_placeholders,
            **_dispatch_placeholders,
            **self.compile_kwargs,
        }
        for name in self.bound_dispatch_params:
            _gen_call_kwargs[name] = self._dispatch_types[name](
                self.compile_kwargs[name]
            )
        for operand in self.declaration.operands:
            if get_origin(tensor := _gen_call_kwargs[operand.name]) is np.ndarray:
                _gen_call_kwargs[operand.name] = type(operand).for_tensor(
                    operand.name, tensor
                )

        # The generation's kernels register here, not in the process-wide
        # registry another thread's manual compile reads. ExternalFunction
        # instances passed as CompileTime[T] params start out registered, so the
        # generator's kernel-call paths see them.
        registry = {
            v for v in _gen_call_kwargs.values() if isinstance(v, ExternalFunction)
        }
        with compile_context(
            **self.compile_kwargs,
            _iron_full_elf=full_elf,
            _iron_object_cache=self._kernel_object_cache(),
            _iron_kernel_registry=registry,
        ):
            with mlir_mod_ctx() as ctx:  # pyright: ignore[reportGeneralTypeIssues]
                bound = inspect.BoundArguments(sig, OrderedDict(_gen_call_kwargs))
                bound.apply_defaults()
                # The generator may reconfigure the state its own key walks
                # (a self-configuring design recording what it learns); the
                # mask pins those mutations so this compile's entry is the
                # one the next lookup finds.
                with _mask_generator_mutations(
                    self.mlir_generator, tuple(self.compile_kwargs.values())
                ):
                    result = self.mlir_generator(*bound.args, **bound.kwargs)
                for parameter in _dispatch_placeholders.values():
                    if not parameter._bound:
                        raise TypeError(
                            f"DispatchTime parameter {parameter.name!r} was not bound "
                            "to a Runtime sequence. Forward every unbound parameter "
                            "once in Runtime(seq, fn_args=[...]) and resolve the Program."
                        )
                # One sequence takes them all, or each entry of the Program does.
                if (
                    len(
                        {
                            tuple(map(id, p._bound))
                            for p in _dispatch_placeholders.values()
                        }
                    )
                    > 1
                ):
                    raise TypeError(
                        "All DispatchTime parameters must belong to one Runtime "
                        "sequence, or each to every entry of the Program."
                    )
                module = ctx.module if result is None else result
                if not module.operation.verify():
                    raise RuntimeError(
                        f"MLIR verification failed for '{self.generator_name}'"
                    )
                generated = _GeneratedDesign.from_module(
                    module,
                    # str() drops locations, and aiecc reports against this text.
                    module.operation.get_asm(enable_debug_info=True),
                    list(registry),
                )

        return generated

    def __hash__(self) -> int:
        # The cache hash includes the active target device. Do not use a
        # CompilableDesign as a stable key while retargeting devices.
        # Fold the 96-bit cache hash down to a signed 64-bit Python hash.
        h = int(self._compute_cache_hash(), 16)
        # Wrap to the range [-(2^63), 2^63-1] by taking modulo and adjusting.
        bits = sys.hash_info.width  # typically 64
        mask = (1 << bits) - 1
        h = h & mask
        if h >= (1 << (bits - 1)):
            h -= 1 << bits
        return h if h != -1 else -2  # -1 is reserved by CPython

    def __repr__(self) -> str:
        return (
            f"CompilableDesign(generator={self.generator_name!r}, "
            f"compile_kwargs={self.compile_kwargs!r})"
        )
