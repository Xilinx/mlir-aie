# npukernel.py -*- Python -*-
#
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .compile.jit._dispatch_bridge import DispatchBridge
from .hostruntime.hostruntime import HostRuntimeError
from .trace import TraceConfig

# The kernel_name a caller leaves out; an explicit None keeps its meaning.
_DEFAULT_KERNEL_NAME: Any = object()


class NPUKernel:
    """Represents a compiled NPU kernel."""

    def __init__(
        self,
        xclbin_path: str | Path | None = None,
        insts_path=None,
        device_index=0,
        kernel_name: str | None = _DEFAULT_KERNEL_NAME,
        trace_config: TraceConfig | None = None,
        num_host_bos: int | None = None,
        elf_path=None,
        dispatch_params: list[str] | None = None,
        dispatch_lib_path=None,
        init_entry: bool = False,
        params_path=None,
    ):
        """Initialize the NPUKernel.

        Args:
            xclbin_path (str | Path | None): Path to the xclbin file. ``None``
                on the full-ELF path (see ``elf_path``).
            insts_path (str | Path | None): Path to the instructions file.
                ``None`` on the full-ELF path, and on a DispatchTime[T]
                design (see ``dispatch_params``) -- both synthesize their
                instruction stream some other way instead of reading a
                static ``insts.bin``.
            device_index (int, optional): Device index. Defaults to 0.
            kernel_name (str | None, optional): Name of the kernel. On the
                full-ELF path this is the ``"<device>:<sequence>"`` XRT kernel
                name. Defaults to ``"main:sequence"``, IRON's device and
                runtime sequence, with ``elf_path``, else to ``"MLIR_AIE"``.
                ``None`` loads the xclbin's first kernel.
            trace_config (TraceConfig | None, optional): Trace configuration. Defaults to None.
            elf_path (str | Path | None, optional): Path to a single
                self-contained full ELF (PDIs + TXN control code).  When set,
                the kernel is loaded standalone via
                ``pyxrt.hw_context(dev, pyxrt.elf(path))`` and ``xclbin_path`` /
                ``insts_path`` are unused.  Defaults to None.
            num_host_bos (int | None, optional): The compiled design's true
                host-buffer count -- the number of ``aie.runtime_sequence``
                operands, including any trace/ctrl-packet buffer the lowering
                appended. This is floor-independent (unlike the kernels.json
                ``boN`` slot count, which aiecc floors to the firmware
                command-chain minimum), so it is the correct value to validate
                host buffer counts against. ``None`` when it could not be
                determined (validation is then skipped).
            dispatch_params (list[str] | None, optional): Declared
                ``DispatchTime[T]`` parameter names for this design, in
                declaration order. ``None``/empty for a design with no
                DispatchTime[T] parameters (the ordinary static/cached path).
            dispatch_lib_path (str | Path | None, optional): Path to the
                compiled dispatch bridge (``dispatch.so``) for a
                DispatchTime[T] design. Required (non-None) whenever
                ``dispatch_params`` is non-empty.
            init_entry (bool, optional): Whether the full ELF has the entry
                aiecc's ``--reconfig-init-entry`` builds. Defaults to False.
            params_path (str | Path | None, optional): The lowering's
                ``params.txt`` for a full ELF whose design declares
                ScratchpadParameters, which a call's ``parameters`` are
                written through. Defaults to None.
        """
        self._xclbin_path = xclbin_path
        self._insts_path = insts_path
        self._elf_path = elf_path
        if kernel_name is _DEFAULT_KERNEL_NAME:
            kernel_name = "main:sequence" if elf_path is not None else "MLIR_AIE"
        self._kernel_name = kernel_name
        self._trace_config = trace_config
        self._device_index = device_index
        self._num_host_bos = num_host_bos
        self._dispatch_params = list(dispatch_params) if dispatch_params else []
        self._dispatch_lib_path = dispatch_lib_path
        self._dispatch_bridge = None
        self._init_entry = init_entry
        self._params_path = params_path

    @property
    def trace_config(self) -> TraceConfig | None:
        """Get the trace configuration.

        Returns:
            TraceConfig | None: The trace configuration.
        """
        return self._trace_config

    @property
    def xclbin_path(self) -> str | Path | None:
        """Get the path to the xclbin file.

        Returns:
            str | Path: The xclbin path.
        """
        return self._xclbin_path

    @property
    def insts_path(self):
        """Get the path to the instructions file.

        Returns:
            str | Path: The instructions path.
        """
        return self._insts_path

    @property
    def elf_path(self):
        """Get the path to the full ELF file, or ``None`` on the xclbin path.

        Returns:
            str | Path | None: The full-ELF path.
        """
        return self._elf_path

    @property
    def init_kernel_name(self) -> str | None:
        """Get the full ELF's init entry, or ``None``.

        Returns:
            str | None: The ``"<device>:reconfig_init"`` entry.
        """
        if not self._init_entry or self.kernel_name is None:
            return None
        return f"{self.kernel_name.partition(':')[0]}:reconfig_init"

    @property
    def params_path(self):
        """Get the ScratchpadParameter table, or ``None`` if the design declares none.

        Returns:
            str | Path | None: The lowering's ``params.txt``.
        """
        return self._params_path

    @property
    def kernel_name(self) -> str | None:
        """Get the kernel name.

        Returns:
            str | None: The kernel name, or ``None`` for the xclbin's first
            kernel.
        """
        return self._kernel_name

    @property
    def num_host_bos(self) -> int | None:
        """Get the compiled design's true host-buffer count.

        Returns:
            int | None: The number of ``aie.runtime_sequence`` memref operands the
            design was compiled with (including any appended trace buffer), or
            ``None`` if it could not be determined.
        """
        return self._num_host_bos

    @property
    def dispatch_params(self) -> list[str]:
        """Get the declared ``DispatchTime[T]`` parameter names, in order.

        Returns:
            list[str]: Empty for a design with no DispatchTime[T] parameters.
        """
        return list(self._dispatch_params)

    @property
    def dispatch_lib_path(self):
        """Get the path to the compiled dispatch bridge shared library.

        Returns:
            str | Path | None: ``None`` for a design with no DispatchTime[T]
            parameters, which dispatches a static ``insts.bin`` instead.
        """
        return self._dispatch_lib_path

    def _generate_dispatch_insts(self, dispatch_scalars: dict | None):
        """Validate this call's scalars and generate its instruction stream."""
        dispatch_scalars = dispatch_scalars or {}
        if not self._dispatch_params:
            if dispatch_scalars:
                raise HostRuntimeError(
                    f"got dispatch scalar(s) {list(dispatch_scalars)} but this "
                    "compiled design declares no DispatchTime[T] parameters"
                )
            return None
        missing = set(self._dispatch_params) - set(dispatch_scalars)
        extra = set(dispatch_scalars) - set(self._dispatch_params)
        if missing or extra:
            raise HostRuntimeError(
                f"dispatch scalar mismatch: missing={missing or None} "
                f"extra={extra or None}; design expects exactly {self._dispatch_params}"
            )
        if self._dispatch_bridge is None:
            if self._dispatch_lib_path is None:
                raise HostRuntimeError(
                    f"design declares DispatchTime[T] parameter(s) "
                    f"{self._dispatch_params!r} but was constructed without a "
                    "dispatch_lib_path; it cannot build a per-call instruction "
                    "stream."
                )
            self._dispatch_bridge = DispatchBridge(
                Path(self._dispatch_lib_path), self._dispatch_params
            )
        return self._dispatch_bridge.generate(dispatch_scalars)

    def instructions(self, **dispatch_scalars) -> np.ndarray:
        """Return the instruction words a call with ``dispatch_scalars`` runs.

        A static design returns its ``insts.bin``. A ``DispatchTime[T]``
        design builds the stream from its dispatch bridge exactly as a call
        does, so a dispatch the guards refuse raises the same
        ``HostRuntimeError``. No NPU is needed.

        Raises:
            ValueError: If this is a full-ELF kernel, whose instructions live
                inside the ELF.
        """
        words = self._generate_dispatch_insts(dispatch_scalars)
        if words is not None:
            return words
        if self._insts_path is None:
            raise ValueError(
                "this kernel has no separate instruction stream (full-ELF mode)"
            )
        return np.fromfile(self._insts_path, dtype=np.uint32)

    @staticmethod
    def check_keywords(dispatch_params: list[str], kwargs: dict) -> None:
        """Reject keywords a kernel with ``dispatch_params`` would not accept.

        Args:
            dispatch_params: The kernel's declared dispatch parameter names.
            kwargs: The keyword arguments of a call.

        Raises:
            TypeError: If a keyword is neither a dispatch parameter nor the
                ``retry`` runtime option.
        """
        unknown = set(kwargs) - set(dispatch_params) - {"retry"}
        if unknown:
            raise TypeError(
                f"NPUKernel got unexpected keyword argument(s): {sorted(unknown)}; "
                f"expected dispatch parameters {dispatch_params!r} "
                "or runtime option 'retry'"
            )

    # Blocking call.
    def __call__(self, *args, parameters: Mapping[str, Any] | None = None, **kwargs):
        """Run the kernel with the given arguments.

        This is a blocking call.

        Args:
            *args: Arguments passed to the kernel.
            parameters: ScratchpadParameter values for this call, by name,
                written to the run's ctrl scratchpad before it starts.
            **kwargs: Declared dispatch scalar values and the optional ``retry``
                runtime load option. A declared dispatch parameter named ``retry``
                takes precedence over the load option.

        Returns:
            The result returned by the runtime ``load_and_run`` call.

        Raises:
            TypeError: If an unknown keyword argument is supplied.
        """
        self.check_keywords(self._dispatch_params, kwargs)
        dispatch_names = set(self._dispatch_params)

        from . import DefaultNPURuntime

        if DefaultNPURuntime is None:
            raise Exception("Cannot run kernel; DefaultNPURuntime not set.")

        dispatch_scalars = {k: v for k, v in kwargs.items() if k in dispatch_names}
        other_kwargs = {k: v for k, v in kwargs.items() if k not in dispatch_names}
        return DefaultNPURuntime.load_and_run(
            self,
            list(args),
            dispatch_scalars=dispatch_scalars or None,
            parameters=parameters,
            **other_kwargs,
        )
