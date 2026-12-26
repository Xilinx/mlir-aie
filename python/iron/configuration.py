# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import collections
import itertools
import logging
from collections.abc import Sequence
from contextlib import contextmanager

import numpy as np

from .. import ir  # pyright: ignore[reportMissingImports, reportAttributeAccessIssue]
from ..dialects.aie import (
    AIEArch,  # pyright: ignore[reportAttributeAccessIssue]
    AIEDevice,  # pyright: ignore[reportAttributeAccessIssue]
    DeviceOp,  # pyright: ignore[reportAttributeAccessIssue]
    RuntimeSequenceOp,  # pyright: ignore[reportAttributeAccessIssue]
    TraceMode,  # pyright: ignore[reportAttributeAccessIssue]
    device,
)
from ..dialects.aie import (
    tile as aie_tile,
)
from ..dialects.aiex import (
    ConfigureOp,  # pyright: ignore[reportAttributeAccessIssue]
    ScratchpadParameterOp,  # pyright: ignore[reportAttributeAccessIssue]
)
from ..helpers.dialects.func import FuncBase
from ..helpers.util import mlir_type_to_np_dtype
from ..utils import trace as trace_utils
from ..utils.compile.jit.context import get_compile_arg
from .buffer import Buffer
from .dataflow.endpoint import ObjectFifoEndpoint
from .dataflow.flow import PacketFlow
from .dataflow.objectfifo import ObjectFifoLink
from .dataflow.objectfifopool import ObjectFifoPoolHandle
from .device import Device, NamedDevice
from .kernel import Kernel
from .lock import Lock
from .resolvable import DeviceResources, PerDeviceConfiguration, Resolvable
from .runtime import Runtime
from .runtime._context import active_configuration, active_configuration_scope
from .scratchpad_parameter import ScratchpadParameter

logger = logging.getLogger(__name__)


def _pool_symbols(pool):
    """Yield the name of every symbol an ObjectFifoPool and its handles claim."""
    yield pool.name
    for buffer in pool.buffers or []:
        yield buffer.name
    for segment in pool.segments:
        yield segment.name
        yield from (
            lock.name
            for lock in (segment.produce_lock, segment.consume_lock)
            if lock is not None
        )
    for handle in pool.handles:
        yield handle.name


class DeviceConfiguration(DeviceResources):
    """A device image and the runtime sequences that use it."""

    def __init__(
        self,
        name: str | Device | None = None,
        device: Device | None = None,
        *,
        workers: Sequence = (),
        runtimes: Sequence[Runtime] = (),
    ) -> None:
        super().__init__()
        if isinstance(name, Device):
            if device is not None:
                raise TypeError("DeviceConfiguration received two devices.")
            device = name
            name = None
        if device is None:
            raise TypeError("DeviceConfiguration requires a device.")
        if name == "":
            raise ValueError("DeviceConfiguration name must not be empty.")
        self._name = name
        self._device = device
        self._workers = list(workers)
        self._runtimes = list(runtimes)
        self._trace_size = None
        self._trace_workers = None
        self._reuse_output_buffer = False
        self._enable_ctrl_pkts = False
        self._egress_shim_col = 0
        self._coretile_events = None
        self._coremem_events = None
        self._memtile_events = None
        self._shimtile_events = None
        self._core_trace_mode = TraceMode.EventTime
        self._owners = None
        self._prebuilt: str | None = None
        self._scratchpad_parameters: list[ScratchpadParameter] = []

        runtime_names = [
            runtime.name for runtime in self._runtimes if runtime.name is not None
        ]
        duplicates = sorted(
            name for name in set(runtime_names) if runtime_names.count(name) > 1
        )
        if duplicates:
            raise ValueError(
                f"DeviceConfiguration {self._name!r} has duplicate runtime names: {duplicates}."
            )
        for runtime in self._runtimes:
            runtime._bind_configuration(self)

    @classmethod
    def from_module(cls, name: str, module: ir.Module) -> DeviceConfiguration:
        """Return a configuration that emits ``module``'s one ``aie.device`` verbatim.

        Each runtime sequence in the device becomes a Runtime of the same name
        and argument types. The ``aiex.scratchpad_parameter`` declarations
        beside the device are declared again with all their attributes, so
        ``Program.compose`` takes it like any other.

        Args:
            name: The configuration's name; the device is renamed to it.
            module: The module holding the device and its declarations.

        Returns:
            The configuration.

        Raises:
            ValueError: ``module`` holds no ``aie.device``, or several; or the
                device needs renaming and an op inside it has its name,
                which the rename would rewrite too.
            TypeError: A sequence argument has no NumPy dtype or a dynamic
                shape, or a scratchpad parameter has no NumPy dtype.
        """
        devices = [op for op in module.body.operations if isinstance(op, DeviceOp)]
        if len(devices) != 1:
            raise ValueError(
                f"DeviceConfiguration.from_module needs a module holding one "
                f"aie.device, not {len(devices)}."
            )
        (device_op,) = devices
        old = ir.StringAttr(device_op.attributes["sym_name"]).value
        if old != name and any(
            "sym_name" in op.attributes
            and ir.StringAttr(op.attributes["sym_name"]).value == old
            for op in device_op.body_region.blocks[0].operations
        ):
            raise ValueError(
                f"aie.device @{old} holds an op named @{old}; renaming the "
                f"device to @{name} would rewrite references to that symbol too."
            )
        with module.context:
            declarations = [
                op
                for op in module.body.operations
                if isinstance(op, ScratchpadParameterOp)
            ]
            parameters = [
                ScratchpadParameter.from_declaration(op) for op in declarations
            ]
            runtimes = []
            for sequence in device_op.body_region.blocks[0].operations:
                if not isinstance(sequence, RuntimeSequenceOp):
                    continue
                types = []
                for arg in sequence.body.blocks[0].arguments:
                    if not isinstance(arg.type, ir.MemRefType):
                        dtype = mlir_type_to_np_dtype(arg.type)
                        if dtype is None:
                            raise TypeError(f"No NumPy dtype for argument {arg.type}.")
                        types.append(dtype)
                        continue
                    memref = ir.MemRefType(arg.type)
                    if not memref.has_static_shape:
                        raise TypeError(
                            f"Argument {memref} has a dynamic shape; a Runtime "
                            "argument's shape is fixed."
                        )
                    dtype = mlir_type_to_np_dtype(memref.element_type)
                    if dtype is None:
                        raise TypeError(f"No NumPy dtype for the elements of {memref}.")
                    types.append(np.ndarray[tuple(memref.shape), np.dtype[dtype]])
                runtime = Runtime(
                    lambda *_: None,
                    types,
                    name=ir.StringAttr(sequence.attributes["sym_name"]).value,
                )
                for parameter in parameters:
                    runtime.register_parameter(parameter)
                runtimes.append(runtime)
            kind = AIEDevice(ir.IntegerAttr(device_op.attributes["device"]).value)
            # The device's reads verify against the declarations, so the text
            # parsed again at resolution keeps them; only the device is cloned.
            text = "\n".join([*(str(op) for op in declarations), str(device_op)])
        configuration = cls(name, NamedDevice.of(kind), runtimes=runtimes)
        configuration._prebuilt = text
        configuration._scratchpad_parameters = parameters
        return configuration

    # Device-local resources may belong to only one configuration.
    def _claim(self, resource, owners: dict[int, "DeviceConfiguration"]) -> None:
        if isinstance(resource, (Kernel, ScratchpadParameter)):
            return
        if isinstance(resource, PerDeviceConfiguration):
            resource._bind_device_configuration(self)
            return
        owner = owners.get(id(resource))
        if owner is not None and owner is not self:
            raise ValueError(
                f"{type(resource).__name__} already belongs to device configuration "
                f"{owner.name!r}; it cannot also belong to {self.name!r}."
            )
        owners[id(resource)] = self

    def claim_runtime_resource(self, resource) -> None:
        if self._owners is None:
            raise RuntimeError(
                "DeviceConfiguration cannot claim runtime resources before resolution."
            )
        self._claim(resource, self._owners)
        self._claim(resource.tile, self._owners)

    def _claim_fifo_graph(self, handle, owners, visited=None, reached=None) -> None:
        if visited is None:
            visited = set()
        fifo = handle._object_fifo
        if id(fifo) in visited:
            return
        visited.add(id(fifo))
        if reached is not None:
            reached.append(fifo)
        self._claim(fifo, owners)
        runtime_handles = {
            runtime_handle
            for runtime in self._runtimes
            for runtime_handle in runtime.fifos
        }
        handles = [candidate for candidate in [fifo._prod, *fifo._cons] if candidate]
        for candidate in handles:
            self._claim(candidate, owners)
            endpoint = candidate.endpoint
            if endpoint in self._workers:
                pass
            elif candidate in runtime_handles:
                pass
            elif isinstance(endpoint, ObjectFifoEndpoint) and not isinstance(
                endpoint, PerDeviceConfiguration
            ):
                pass
            elif not isinstance(endpoint, ObjectFifoLink):
                raise ValueError(
                    f"ObjectFifo {fifo.display_name!r} has an endpoint outside device "
                    f"configuration {self.name!r}."
                )
            if isinstance(endpoint, PerDeviceConfiguration):
                self._claim(endpoint, owners)
            if isinstance(endpoint, ObjectFifoLink):
                self._claim(endpoint, owners)
                for linked in [*endpoint._srcs, *endpoint._dsts]:
                    if linked._object_fifo is not fifo:
                        self._claim_fifo_graph(linked, owners, visited, reached)

    @property
    def name(self) -> str | None:
        return self._name

    def _assign_name(self, name: str) -> None:
        if self._name is None:
            self._name = name

    @property
    def device(self) -> Device:
        return self._device

    @property
    def workers(self) -> list:
        return list(self._workers)

    @property
    def runtimes(self) -> list[Runtime]:
        return list(self._runtimes)

    @property
    def scratchpad_parameters(self) -> list[ScratchpadParameter]:
        """The parameters a prebuilt device declares beside it, used or not by a sequence."""
        return list(self._scratchpad_parameters)

    @contextmanager
    def configure(self):
        if active_configuration() is not None:
            raise RuntimeError("Nested configuration scopes are not supported.")
        op = ConfigureOp(self._name)
        block = ir.Block.create_at_start(op.body)
        with ir.InsertionPoint(block), active_configuration_scope(self):
            yield self

    def enable_trace(
        self,
        trace_size: int | None = None,
        workers: list | None = None,
        reuse_output_buffer: bool = False,
        coretile_events: list | None = None,
        coremem_events: list | None = None,
        memtile_events: list | None = None,
        shimtile_events: list | None = None,
        egress_shim_col: int = 0,
        core_trace_mode=TraceMode.EventTime,
        enable_ctrl_pkts: bool = False,
    ) -> None:
        if enable_ctrl_pkts and reuse_output_buffer:
            raise ValueError(
                "enable_ctrl_pkts needs a dedicated trace buffer; "
                "it cannot be combined with reuse_output_buffer."
            )
        self._trace_size = trace_size
        self._trace_workers = workers
        self._reuse_output_buffer = reuse_output_buffer
        self._enable_ctrl_pkts = enable_ctrl_pkts
        self._coretile_events = coretile_events
        self._coremem_events = coremem_events
        self._memtile_events = memtile_events
        self._shimtile_events = shimtile_events
        self._core_trace_mode = core_trace_mode
        self._egress_shim_col = egress_shim_col

    # Device-local symbols share one namespace inside this configuration: an
    # explicit name may be claimed once, and unnamed ones take fresh names.
    def _name_unnamed(self) -> None:
        fifos = [h._object_fifo for runtime in self._runtimes for h in runtime.fifos]
        fifos += [
            h._object_fifo
            for worker in self._workers
            for h in worker.fifos
            if not isinstance(h, ObjectFifoPoolHandle)
        ]
        fifos = list(dict.fromkeys(fifos))
        for fifo in fifos:
            for handle in [fifo._prod, *fifo._cons]:
                link = handle.endpoint if handle is not None else None
                if isinstance(link, ObjectFifoLink):
                    reached = [h._object_fifo for h in [*link._srcs, *link._dsts]]
                    fifos += [
                        reached_fifo
                        for reached_fifo in reached
                        if reached_fifo not in fifos
                    ]
        rtps = [
            buffer
            for worker in self._workers
            for buffer in worker.buffers
            if buffer._use_write_rtp
        ]
        rtps = list(dict.fromkeys(rtps))
        pools = [
            handle.pool
            for worker in self._workers
            for handle in worker.fifos
            if isinstance(handle, ObjectFifoPoolHandle)
        ]
        pools = list(dict.fromkeys(pools))
        named = [(fifo.name, "ObjectFifo") for fifo in fifos if fifo.name is not None]
        named += [(b._name, "Buffer") for b in rtps if b._name is not None]
        claimed = {}
        for name, kind in named:
            if name in claimed:
                kinds = (
                    f"two {kind}s"
                    if claimed[name] == kind
                    else "an ObjectFifo and a Buffer"
                )
                raise ValueError(
                    f"configuration {self._name!r} names symbol {name!r} twice "
                    f"({kinds}); leave one unnamed or rename it"
                )
            claimed[name] = kind
        taken = set(claimed)
        taken.update(flow.name for flow in self._flows if flow.name is not None)
        for pool in pools:
            taken.update(name for name in _pool_symbols(pool) if name is not None)
        taken.update(worker.name for worker in self._workers if worker.name)
        # Symbols the device holds besides the objects named here: kernels,
        # runtime sequences and scratchpad parameters. A variable that shares
        # one's name is numbered past it.
        taken.update(
            arg.name
            for worker in self._workers
            for arg in worker.flat_fn_args
            if isinstance(arg, Kernel)
        )
        taken.update(runtime.name for runtime in self._runtimes if runtime.name)
        taken.update(
            parameter.name
            for runtime in self._runtimes
            for parameter in runtime.scratchpad_parameters
        )
        # Buffers and locks a Worker, a TileDma or the configuration holds.
        # Unnamed ones stay unnamed (the compiler names them) unless their
        # statement names them.
        buffers, locks = [], list(self._locks)
        for worker in self._workers:
            buffers += worker.buffers
            locks += [arg for arg in worker.flat_fn_args if isinstance(arg, Lock)]
        for tile_dma in self._tile_dmas:
            dma_buffers, dma_locks = tile_dma.all_buffers_and_locks()
            buffers += dma_buffers
            locks += dma_locks
        buffers = [b for b in dict.fromkeys(buffers) if b not in rtps]
        locks = list(dict.fromkeys(locks))
        taken.update(b._name for b in buffers if b._name is not None)
        taken.update(lock._name for lock in locks if lock._name is not None)

        def fresh(prefix):
            name = next(
                candidate
                for index in itertools.count()
                if (candidate := f"{prefix}{index}") not in taken
            )
            taken.add(name)
            return name

        def claim(preferred):
            if preferred in taken:
                return fresh(f"{preferred}_")
            taken.add(preferred)
            return preferred

        # How many unnamed objects each source name would go to, so that a
        # name several share is numbered from 0 on every one of them.
        unnamed = [fifo for fifo in fifos if fifo.name is None]
        unnamed += [b for b in rtps + buffers if b._name is None]
        unnamed += [lock for lock in locks if lock._name is None]
        unnamed += [flow for flow in self._flows if flow.name is None]
        unnamed += [worker for worker in self._workers if worker.name is None]
        unnamed += [pool for pool in pools if pool.name is None]
        # Each reads the declaring source, so it is read once per object.
        bases = {obj: obj._site.assigned_name() for obj in unnamed}
        shared = collections.Counter(bases.values())

        def from_source(obj, prefix):
            # Named after the variable the user's statement assigns it to,
            # numbered from 0 when several share one, else after its kind (or
            # left unnamed, with no kind).
            base = bases[obj]
            if base is None:
                name = fresh(prefix) if prefix else None
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "%s is not assigned to a variable where it is built; %s",
                        obj._site.describe(type(obj).__name__),
                        f"named {name}" if name else "the compiler names it",
                    )
                return name
            if shared[base] == 1 and base not in taken:
                taken.add(base)
                return base
            return fresh(base + "_")

        for fifo in fifos:
            if fifo.name is None:
                fifo.name = from_source(fifo, "of")
        for buffer in rtps:
            if buffer._name is None:
                buffer._name = from_source(buffer, "rtp")
        for buffer in buffers:
            if buffer._name is None:
                buffer._name = from_source(buffer, None)
        for lock in locks:
            if lock._name is None:
                lock._name = from_source(lock, None)
        for pool in pools:
            if pool.name is None:
                pool.name = from_source(pool, "pool")
        for pool in pools:
            pool.name_symbols(claim)
        for flow in self._flows:
            if flow.name is None:
                flow._name = from_source(
                    flow, "packetflow" if isinstance(flow, PacketFlow) else "flow"
                )
        # A Worker's name is not a symbol; it names the core's location.
        for worker in self._workers:
            if worker.name is None:
                worker.name = from_source(worker, "worker")

    def resolve(
        self,
        *,
        device_name: str,
        loc: ir.Location,
        entries: "list[Runtime]",
        owners: dict[int, "DeviceConfiguration"],
    ) -> None:
        """Emit this configuration as one ``aie.device`` operation.

        Args:
            device_name: The symbol of the emitted ``aie.device``.
            loc: The location of the emitted operations.
            entries: The Program's host entries; on a full ELF each of this
                configuration's entries loads its PDI first.
            owners: The configuration owning each resource, by ``id``.
        """
        # The remaining emission order matches the dependencies between device ops.
        self._owners = owners
        if self._prebuilt is not None:
            prebuilt = ir.Module.parse(self._prebuilt)  # alive while cloned
            (op,) = [o for o in prebuilt.body.operations if isinstance(o, DeviceOp)]
            clone = op.clone(ip=ir.InsertionPoint.current)
            old = ir.StringAttr(clone.attributes["sym_name"]).value
            clone.attributes["sym_name"] = ir.StringAttr.get(device_name)
            ir.SymbolTable.replace_all_symbol_uses(old, device_name, clone.operation)
            if get_compile_arg("_iron_full_elf"):
                for entry in entries:
                    if entry not in self._runtimes:
                        continue
                    (sequence,) = [
                        o
                        for o in clone.body_region.blocks[0].operations
                        if isinstance(o, RuntimeSequenceOp)
                        and ir.StringAttr(o.attributes["sym_name"]).value == entry.name
                    ]
                    entry.load_pdi_first(sequence.body.blocks[0], device_name)
            return
        self._name_unnamed()
        device_type = type(self._device)
        self._device = device_type()  # pyright: ignore[reportCallIssue]
        current_device = self._device

        for runtime in self._runtimes:
            self._claim(runtime, owners)
        for worker in self._workers:
            self._claim(worker, owners)

        @device(current_device.resolve(), sym_name=device_name, loc=loc)
        def device_body():
            # First-use order, not name order: the order these are emitted in
            # steers placement, and a name is only what its Python variable
            # happened to be called.
            all_fifos = dict.fromkeys(
                handle for runtime in self._runtimes for handle in runtime.fifos
            )
            all_pools = {}
            for worker in self._workers:
                for handle in worker.fifos:
                    # A pool handle states one end only, so it has no fifo graph
                    # to walk and no delegate tile to follow.
                    if isinstance(handle, ObjectFifoPoolHandle):
                        all_pools[handle] = None
                    else:
                        all_fifos[handle] = None

            all_tiles = []
            for worker in self._workers:
                all_tiles.append(worker.tile)
                for barrier in worker._barriers:
                    self._claim(barrier, owners)
                for arg in worker.flat_fn_args:
                    if isinstance(arg, Resolvable):
                        self._claim(arg, owners)
                        all_tiles.extend(arg.tiles())
            reached = []
            for handle in all_fifos:
                self._claim_fifo_graph(handle, owners, reached=reached)
                all_tiles.extend(
                    [endpoint.tile for endpoint in handle.all_of_endpoints()]
                )
            # A fifo reached only through links, as the middle of a chain of
            # forwards is, has endpoints no worker or runtime names.
            for fifo in reached:
                for candidate in [fifo._prod, *fifo._cons]:
                    if candidate and candidate.endpoint is not None:
                        all_tiles.append(candidate.endpoint.tile)
                delegate = fifo._delegate_tile
                if delegate is not None:
                    all_tiles.append(delegate)
            for handle in all_pools:
                self._claim(handle.pool, owners)
                all_tiles.extend(handle.tiles())
                # The pool names these but does not own them, so nothing else
                # would claim one a hand-written DMA program never mentions.
                for resource in handle.pool.resources():
                    self._claim(resource, owners)
                    all_tiles.extend(resource.tiles())
            for flow in self._flows:
                self._claim(flow, owners)
                all_tiles.extend(flow.all_tiles())
            for tile_dma in self._tile_dmas:
                self._claim(tile_dma, owners)
                all_tiles.extend(tile_dma.all_tiles())
                buffers, locks = tile_dma.all_buffers_and_locks()
                for resource in [*buffers, *locks]:
                    self._claim(resource, owners)
            for lock in self._locks:
                self._claim(lock, owners)
                all_tiles.append(lock.tile)

            for tile in all_tiles:
                self._claim(tile, owners)
                current_device.resolve_tile(tile)

            for handle in all_fifos:
                handle.resolve()
            for handle in all_pools:
                for resource in handle.pool.resources():
                    if isinstance(resource, Buffer):
                        resource.place(handle.pool.tile)
                    resource.resolve()
                handle.resolve()
            for lock in self._locks:
                lock.resolve()
            for tile_dma in self._tile_dmas:
                buffers, locks = tile_dma.all_buffers_and_locks()
                for lock in locks:
                    lock.resolve()
                for buffer in buffers:
                    buffer.place(tile_dma.tile)
                    buffer.resolve()

            for worker in self._workers:
                for arg in worker.flat_fn_args:
                    if isinstance(arg, FuncBase):
                        arg.emit()
                    elif isinstance(arg, Resolvable):
                        if arg not in self._flows and arg not in self._tile_dmas:
                            arg.resolve()

            for worker in self._workers:
                worker.resolve()
            for worker in self._workers:
                for cascade in worker._outgoing_cascades:
                    if cascade._dst not in self._workers:
                        raise ValueError(
                            "CascadeFlow endpoints must belong to the same device "
                            f"configuration {self.name!r}."
                        )
                    self._claim(cascade, owners)
                    self._claim(cascade._dst, owners)
                    cascade.resolve()

            self.resolve_tile_dmas()

            if self._trace_workers is not None:
                tiles_to_trace = [worker.tile.op for worker in self._trace_workers]
            else:
                tiles_to_trace = [
                    worker.tile.op
                    for worker in self._workers
                    if worker.trace is not None
                ]
            if self._trace_size is not None and self._trace_size > 0:
                # On AIE4 hw, traces gated on the default channels 15/14
                # never start; 3/4 work.
                trace_broadcasts = (
                    {"start_broadcast": 3, "stop_broadcast": 4}
                    if current_device.arch == AIEArch.AIE4
                    else {}
                )
                trace_utils.configure_trace(
                    tiles_to_trace,
                    coretile_events=self._coretile_events,
                    coremem_events=self._coremem_events,
                    memtile_events=self._memtile_events,
                    shimtile_events=self._shimtile_events,
                    core_trace_mode=self._core_trace_mode,
                    **trace_broadcasts,
                )

            # Not the egress shim: its DMA channel stays busy until the trace ends.
            ctrl_pkt_shim = None
            if self._enable_ctrl_pkts and self._trace_size:
                if current_device.arch not in (AIEArch.AIE2, AIEArch.AIE2p):
                    raise ValueError(
                        "enable_ctrl_pkts is only supported on AIE2 and AIE2p "
                        f"devices, not {current_device.arch.name}."
                    )
                if self._egress_shim_col + 1 >= current_device.cols:
                    raise ValueError(
                        "enable_ctrl_pkts needs the shim tile in the column after "
                        f"egress_shim_col, but the device has {current_device.cols} "
                        "column(s)."
                    )
                if any(
                    (tile.col, tile.row) == (self._egress_shim_col + 1, 0)
                    for tile in all_tiles
                ):
                    raise ValueError(
                        "enable_ctrl_pkts needs the shim tile in the column after "
                        "egress_shim_col to itself, but the design places an "
                        "endpoint on it."
                    )
                ctrl_pkt_shim = aie_tile(self._egress_shim_col + 1, 0)
                trace_utils.configure_packet_ctrl_flow(tiles_to_trace, ctrl_pkt_shim)

            for runtime in self._runtimes:
                implicit_configure_device_ref = (
                    device_name
                    if runtime in entries and get_compile_arg("_iron_full_elf")
                    else None
                )
                runtime.resolve(
                    trace_size=self._trace_size,
                    reuse_output_buffer=self._reuse_output_buffer,
                    egress_shim_col=self._egress_shim_col,
                    ctrl_pkt_shim=ctrl_pkt_shim,
                    traced_tiles=tiles_to_trace,
                    implicit_configure_device_ref=implicit_configure_device_ref,
                    device=current_device,
                )

            for flow in self._flows:
                flow.resolve()
