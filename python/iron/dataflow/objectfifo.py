# objectfifo.py -*- Python -*-
#
# Copyright (C) 2024 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import numpy as np

from ... import ir  # pyright: ignore[reportMissingImports, reportAttributeAccessIssue]
from ...dialects._aie_enum_gen import (  # pyright: ignore[reportMissingImports]
    AIETileType,
    ObjectFifoLinkMode,
    ObjectFifoPort,
    ObjectFifoRole,
    WireBundle,
)
from ...dialects._aie_ops_gen import (  # pyright: ignore[reportMissingImports]
    ObjectFifoCreateOp,
    route,
    route_endpoint,
)
from ...dialects.aie import Port, Transport, buffer, object_fifo, object_fifo_link
from ...helpers.npdtypes import (
    NpuDType,
    is_block_float,
    np_ndarray_type_get_dtype,
    np_ndarray_type_get_shape,
    np_ndarray_type_of,
    pack_pad_value,
    single_elem_or_list_to_list,
)
from ...helpers.sourceloc import Declared, SourceSite, iron_name
from ...helpers.taplib import TensorAccessPattern
from ...helpers.taplib._symbolic import sprod
from ...helpers.util import np_ndarray_type_to_memref_type
from ..buffer import Resident
from ..device import AnyComputeTile, AnyMemTile, AnyShimTile, Tile
from ..resolvable import NotResolvedError, PerDeviceConfigurationResolvable
from ..runtime._context import active_recording
from ..scratchpad_parameter import ScratchpadParameter
from .endpoint import ObjectFifoEndpoint
from .objectfifopool import ObjectFifoPool, ObjectFifoPoolHandle, PoolSegment

if TYPE_CHECKING:
    from ...utils.compile.jit.markers import In, InOut, Out


def _object_walk(
    tap: TensorAccessPattern | None, what: str, can_pad: bool = False
) -> TensorAccessPattern | None:
    """Return `tap` after checking that it is a stream walk an ObjectFifo can take."""
    if tap is None:
        return None
    if not isinstance(tap, TensorAccessPattern):
        raise TypeError(
            f"{what} takes a TensorAccessPattern, got {type(tap).__name__}; "
            "TensorAccessPattern(shape, 0, sizes, strides) spells out a walk "
            "by its numbers"
        )
    object_fifo.stream_dims(tap, what, can_pad)
    return tap


def _check_walk_size(
    tap: TensorAccessPattern | None, sizes: list[int], emits: int | None, what: str
) -> None:
    """Check that `tap` walks a tensor of each of `sizes` elements, padded to `emits` unless None."""
    if tap is None:
        return
    numel = sprod(tap.tensor_dims)
    for size in sizes:
        if numel != size:
            raise ValueError(
                f"{what} {tap!r} walks a tensor of shape {tuple(tap.tensor_dims)}, "
                f"but each transfer moves {size} elements"
            )
    padded = sprod(tap.padded_sizes)
    if emits is not None and tap.padding is not None and padded != emits:
        raise ValueError(
            f"{what} {tap!r} emits {padded} elements, "
            f"but each object it fills has {emits}"
        )


def _same_shim_pin(a: "Tile | None", b: "Tile | None") -> bool:
    """Whether two shim-tile re-pin requests refer to the same placement.

    Tile.__eq__ is identity-based, so compare by (col, row); two unpinned
    (None or col/row None) tiles are considered the same.
    """
    if a is None or b is None:
        return a is b
    return (a.col, a.row) == (b.col, b.row)


class ObjectFifo(Declared, PerDeviceConfigurationResolvable):
    """A synchronized, explicit dataflow channel between IRON program components such as [`Worker`][aie.iron.Worker]s and the [`Runtime`][aie.iron.Runtime].

    Internally, an ObjectFifo is a circular buffer with a given depth and
    element type. Its users are explicitly either a *producer* or a
    *consumer*, and each user holds an [`ObjectFifoHandle`][aie.iron.dataflow.objectfifo.ObjectFifoHandle]
    carrying its (possibly unplaced) tile.

    Example:
        ```python
        of = ObjectFifo(np.ndarray[(1024,), np.dtype[np.int32]], name="in")
        producer = of.prod()   # one producer handle
        consumer = of.cons()   # one or more consumer handles
        ```
    """

    def __init__(
        self,
        obj_type: type[np.ndarray] | In | Out | InOut,
        *,
        depth: int | None = 2,
        name: str | None = None,
        to_stream: TensorAccessPattern | None = None,
        from_stream_per_cons: TensorAccessPattern | None = None,
        plio: bool = False,
        pad_value: int = 0,
        disable_synchronization: bool = False,
        repeat_count: int | None = None,
        delegate_tile: Tile | None = None,
        transport: Transport | str | None = None,
        init_values: list[np.ndarray] | None = None,
        consumer_obj_type: type[np.ndarray] | In | Out | InOut | None = None,
        release_strategy: str | None = None,
        resident: Resident | None = None,
    ):
        """Construct an ObjectFifo.

        Args:
            obj_type (type[np.ndarray] | In | Out | InOut): The type of each buffer in the
                ObjectFifo, or a generator's tensor operand.
            depth (int | None, optional): The default depth of the ObjectFifo endpoints. Defaults to 2.
            name (str | None, optional): The name of the ObjectFifo. If None is
                given, its DeviceConfiguration names it. Defaults to None.
            to_stream (TensorAccessPattern | None, optional): How the producer's DMA
                walks each object onto the AXI stream: a pattern over a tensor the
                size of one object (of each input's object, for a join's output),
                at offset 0. A padded one (from ``.pad()``) also pads the stream,
                on a MemTile. A forwarded fifo's pattern may instead walk the whole
                stream of input objects (see ``forward()``). Defaults to None (a
                linear walk).
            from_stream_per_cons (TensorAccessPattern | None, optional): How each
                consumer's DMA writes the stream into its object (into each
                output's object, for a distribute's input), as for ``to_stream``
                but unpadded. Defaults to None (a linear walk).
            plio (bool, optional): Whether the ObjectFifo uses PLIO connections. Defaults to False.
            pad_value (int, optional): Per-element constant value used to fill the padding
                of a padded ``to_stream``. Packed into the raw 32-bit CONSTANT_PAD_VALUE
                register using this fifo's element width. Defaults to 0.
            disable_synchronization (bool, optional): When True, disables lock-based
                synchronization on the ObjectFifo. Defaults to False.
            repeat_count (int | None, optional): If set, the sending end replicates
                each object this many times before moving on to the next one. The
                receiving end covers a whole batch in one acquire, so its lock
                initializers scale to match. Distinct from ``iter_count``
                (BD-chain iteration count). Defaults to None.
            delegate_tile (Tile | None, optional): Shared-memory delegate tile. When set, the
                ObjectFifo's underlying buffer pool is allocated on this tile's memory module
                instead of the default placement. Lowers to ``aie.objectfifo.allocate``. *Only
                valid when both producer and consumer have shared-memory access to the
                delegate tile* (e.g. self-loop fifos where prod == cons, or fifos between
                adjacent tiles spilling to a neighboring MemTile). The delegate is the storage
                location, not a producer- or consumer-side concept; the underlying op verifier
                rejects this if either endpoint cannot share memory with the delegate.
                Defaults to None.
            transport (Transport | str | None, optional): Which hardware path carries the
                objects. ``Transport.dma()`` forces the DMAs even when producer and consumer
                share memory, and ``Transport.shared_mem()`` insists on shared memory.
                ``Transport.dma(packet=Packet())`` routes the fifo as an
                ``aie.packet_flow`` sharing the stream with other packet flows, and
                ``Packet(id=7)`` pins the 5-bit header for designs that route on it.
                ``Transport.dma(packet=Packet(), out_of_order=True)`` selects receiving
                buffer descriptors through packet headers, allowing FIFOs to share an
                S2MM channel. None leaves the choice to the lowering, which is the same
                as ``Transport.auto()``.
                What drives each end, a DMA channel or a core stream port, is the ``port``
                of [`prod`][aie.iron.dataflow.objectfifo.ObjectFifo.prod] and
                [`cons`][aie.iron.dataflow.objectfifo.ObjectFifo.cons].
                Lowers to the ``transport`` attribute on the underlying ``aie.objectfifo`` op.
                Defaults to None.
            init_values (list[np.ndarray] | None, optional): Per-buffer static initial values
                for the producer endpoint. One ndarray per producer-side buffer; the producer
                tile must be able to hold static data at design startup (e.g. a MemTile).
                Lowers to the ``initValues`` attribute on the underlying ``aie.objectfifo``
                op. Defaults to None.
            consumer_obj_type (type[np.ndarray] | None, optional): Consumer element type for
                asymmetric transfer granularity. When set, the producer sends obj_type-sized
                transfers and the consumer receives consumer_obj_type-sized transfers.
                Either element count must be an integer multiple of the other.
                Where the ends share memory and the consumer takes several of the
                producer's objects, the producer fills each of the consumer's in
                place, one piece per acquire and release; where it takes a piece
                of one, it drains each of the producer's in place likewise.
                Defaults to None.
            release_strategy (str | None, optional): What a release on the producer
                handle starts. ``"cycle_buffers"``, the default, leaves the sending
                DMA to walk the pool's buffers on its own. ``"push_queue"`` has the
                core push the descriptor of each buffer it releases, which is what
                lets two ObjectFifos share a sending channel. Defaults to None.
            resident (Resident | None, optional): The producer's one object is
                the data an earlier configuration left for ``resident`` on the
                producer's tile: it starts full and nothing fills it, so with
                no producer the tile sends it again whenever a consumer has
                room, each call. Needs a depth of one and ``resident``'s type.
                Defaults to None.

        Raises:
            TypeError: If a stream walk is not a ``TensorAccessPattern``.
            ValueError: If ``depth`` is provided and is less than 1, or a stream
                walk is staged, has a nonzero offset, or pads a consumer.
        """
        self._site = SourceSite.capture()
        self._depth = depth
        if self._depth is not None and self._depth < 1:
            raise ValueError(
                f"Default ObjectFifo depth must be > 0, but got {self._depth}"
            )
        self._obj_type = np_ndarray_type_of(obj_type)
        self._consumer_obj_type: type[np.ndarray] | None = (
            None if consumer_obj_type is None else np_ndarray_type_of(consumer_obj_type)
        )
        self._to_stream = _object_walk(to_stream, "to_stream", can_pad=True)
        self._from_stream_per_cons = _object_walk(
            from_stream_per_cons, "from_stream_per_cons"
        )
        self._plio = plio
        self._pad_value = pad_value
        self.name = name
        self._op: ObjectFifoCreateOp | None = None
        self._prod: ObjectFifoHandle | None = None
        self._cons: list[ObjectFifoHandle] = []
        self._resolving = False
        self._iter_count: int | None = None
        self._repeat_count: int | None = repeat_count
        self._disable_synchronization: bool = disable_synchronization
        # Delegate tile for shared-memory buffer placement (lowers to aie.objectfifo.allocate).
        # Must be resolved before resolve() runs; DeviceConfiguration finds it via
        # ObjectFifo._delegate_tile when collecting tiles to assign MLIR ops to.
        self._delegate_tile: Tile | None = delegate_tile
        self._transport: Transport | None = Transport.coerce(transport)
        self._init_values: list[np.ndarray] | None = init_values
        self._release_strategy: str | None = release_strategy
        if resident is not None and (
            resident.type != self._obj_type
            or init_values is not None
            or self._depth != 1
        ):
            raise ValueError(
                f"ObjectFifo resident for {resident.name!r} needs its type "
                f"{resident.type}, a depth of 1 and no init_values."
            )
        self._resident: Resident | None = resident

    @property
    def depth(self) -> int | None:
        """The default depth of the ObjectFifo's endpoints; ``prod()`` and ``cons()`` may override it."""
        return self._depth

    @property
    def delegate_tile(self) -> Tile | None:
        """The tile whose memory module keeps the objects (``aie.objectfifo.allocate``), or None; see ``__init__``."""
        return self._delegate_tile

    @delegate_tile.setter
    def delegate_tile(self, tile: Tile | None) -> None:
        if self._op is not None:
            raise ValueError(
                f"{self.display_name} is resolved; its objects' tile is set before"
            )
        self._delegate_tile = tile

    @property
    def links(self) -> list["ObjectFifoLink"]:
        """The links this fifo's ends are bound to so far, its producer's first; an end bound to anything else, or not yet, is left out."""
        ends = [self._prod, *self._cons] if self._prod else self._cons
        return [
            end.endpoint for end in ends if isinstance(end.endpoint, ObjectFifoLink)
        ]

    @property
    def from_stream_per_cons(self) -> TensorAccessPattern | None:
        """How each consumer's DMA writes the stream into its object, unless ``cons()`` overrides it; None for a linear walk."""
        return self._from_stream_per_cons

    @property
    def to_stream(self) -> TensorAccessPattern | None:
        """How the producer's DMA walks each object onto the stream; None for a linear walk."""
        return self._to_stream

    @property
    def display_name(self) -> str:
        """The name, or before one is assigned, how an error names it."""
        return self.name or self._site.describe(type(self).__name__)

    @property
    def op(self) -> ObjectFifoCreateOp:
        if self._op is None:
            raise NotResolvedError()
        return self._op

    @property
    def shape(self) -> Sequence[int]:
        """The shape of each buffer belonging to the ObjectFifo."""
        return np_ndarray_type_get_shape(self._obj_type)

    @property
    def dtype(self) -> type[NpuDType]:
        """The per-element data type of each element in each buffer belonging to the ObjectFifo."""
        return np_ndarray_type_get_dtype(self._obj_type)

    @property
    def obj_type(self) -> type[np.ndarray]:
        """The tensor type of each buffer belonging to the ObjectFifo."""
        return self._obj_type

    @property
    def repeat_count(self) -> int | None:
        """How many times the sending end replicates each object, or None; see ``__init__``."""
        return self._repeat_count

    @property
    def transport(self) -> Transport | None:
        """The hardware path asked for, or None for the lowering's choice; see ``__init__``."""
        return self._transport

    @property
    def consumer_obj_type(self) -> type[np.ndarray]:
        """The tensor type of each buffer at a consumer: ``obj_type`` unless the transfer is asymmetric."""
        return self._consumer_obj_type or self._obj_type

    def set_iter_count(self, iter_count: int):
        """Set how many times each end of the ObjectFifo cycles through its buffers.

        Args:
            iter_count (int): Passes each end's BD chain makes before it stops.
                Both ends carry ``depth * repeat_count * iter_count`` objects, so
                a sending end replicating each object ``repeat_count`` times
                makes that many fewer passes than the receiving end opposite it.
                - Must be in range [1, 256]

        Raises:
            ValueError: If iter_count is outside the valid range [1, 256]
        """
        if not iter_count or iter_count < 1 or iter_count > 256:
            raise ValueError("Iter count must be in [1, 256] range.")

        self._iter_count = iter_count

    def __str__(self) -> str:
        prod_endpoint = None
        if self._prod:
            prod_endpoint = self._prod.endpoint
        return (
            f"{self.__class__.__name__}({self._obj_type}, "
            f"depth={self.depth}, name='{self.display_name}', "
            f"prod={prod_endpoint}, cons={[c.endpoint for c in self._cons]})"
        )

    def prod(
        self,
        depth: int | None = None,
        port: Port | None = None,
        tile: Tile | None = None,
    ) -> ObjectFifoHandle:
        """Return an ObjectFifoHandle of type producer.

        Each ObjectFifo may have only one producer handle, so if one already
        exists, a new reference to this handle will be returned.

        Args:
            depth (int | None, optional): The depth of the buffers at the endpoint corresponding to the producer handle.
                Given, it is that end's pool exactly, but on an out-of-order
                ObjectFifo, where it is a floor: the end keeps at least one more
                than its core's largest acquire, as with the ObjectFifo's depth.
                A Worker's end not given one is then spread by its core's acquires
                (a per-end 0); a runtime's or a link's end, an out-of-order end, a
                depth of 1 and a producer filled by init_values keep the
                ObjectFifo's depth. With no handle given a depth, every end takes
                the ObjectFifo's depth, which the lowering spreads over the ends
                by their acquires. Defaults to None.
            port (Port | None, optional): What drives the producer end:
                ``Port.dma(1)`` pins DMA channel 1, and ``Port.stream(0)`` wires it to
                the core's stream port 0. Defaults to None (a DMA channel allocation picks).
            tile (Tile | None, optional): When this handle drives an ObjectFifo
                from the runtime (passed in ``Runtime`` ``fn_args``), the shim tile
                its host-side DMA binds to. Defaults to None (any available shim tile).

        Raises:
            ValueError: Arguments are validated
            ValueError: If depth was not specified on ObjectFifo construction, depth must be specified here.

        Returns:
            ObjectFifoHandle: The producer handle to this ObjectFifo.
        """
        if self._prod:
            if depth is None:
                if self._depth is None:
                    raise ValueError("If depth is None, then depth must be specified.")
                else:
                    depth = self._depth
            elif depth < 1:
                raise ValueError(f"Depth must be > 1, but got {depth}")
            if port is not None and self._prod.port != port:
                raise ValueError(
                    f"Producer handle for {self.display_name} already pinned to "
                    f"{self._prod.port}, cannot re-pin to {port}."
                )
            if tile is not None and not _same_shim_pin(self._prod._shim_tile, tile):
                raise ValueError(
                    f"Producer handle for {self.display_name} already pinned to shim tile "
                    f"{self._prod._shim_tile}, cannot re-pin to {tile}."
                )
        else:
            self._prod = ObjectFifoHandle(self, True, depth, port=port, tile=tile)
        return self._prod

    def cons(
        self,
        depth: int | None = None,
        from_stream: TensorAccessPattern | None = None,
        port: Port | None = None,
        tile: Tile | None = None,
    ) -> ObjectFifoHandle:
        """Return an ObjectFifoHandle of type consumer.

        Each ObjectFifo may have multiple consumers, so this will return a new
        consumer handle every time it is called.

        Args:
            depth (int | None, optional): The depth of the buffers at the endpoint corresponding to this consumer handle.
                Given, it is that end's pool exactly, but on an out-of-order
                ObjectFifo, where it is a floor: the end keeps at least one more
                than its core's largest acquire, as with the ObjectFifo's depth.
                A Worker's end not given one is then spread by its core's acquires
                (a per-end 0); a runtime's or a link's end, an out-of-order end, a
                depth of 1 and a producer filled by init_values keep the
                ObjectFifo's depth. With no handle given a depth, every end takes
                the ObjectFifo's depth, which the lowering spreads over the ends
                by their acquires. Defaults to None.
            from_stream (TensorAccessPattern | None, optional): How this consumer's DMA writes
                the stream into its object (see ``from_stream_per_cons``). Defaults to None.
            port (Port | None, optional): What drives this consumer end:
                ``Port.dma(1)`` pins DMA channel 1, and ``Port.stream(0)`` wires it to
                the core's stream port 0. Defaults to None (a DMA channel allocation picks).
            tile (Tile | None, optional): When this handle drains an ObjectFifo to
                the runtime (passed in ``Runtime`` ``fn_args``), the shim tile its
                host-side DMA binds to. Defaults to None (any available shim tile).

        Raises:
            ValueError: Arguments are validated

        Returns:
            ObjectFifoHandle: A consumer handle to this ObjectFifo.
        """
        if depth is None and self._depth is None:
            raise ValueError("If depth is None, then depth must be specified.")

        self._cons.append(
            ObjectFifoHandle(
                self,
                is_prod=False,
                depth=depth,
                from_stream=from_stream,
                port=port,
                tile=tile,
            )
        )
        return self._cons[-1]

    def tiles(self, cons_only: bool = False) -> list[Tile]:
        """Return the placement tiles corresponding to the endpoints of all handles of this ObjectFifo.

        Raises:
            ValueError: A producer or consumer handle is missing, or is not
                passed to a Worker, a Runtime or a link.

        Returns:
            list[Tile]: A list of tiles of the endpoints of this ObjectFifo.
        """
        endpoints = [] if cons_only else self._get_endpoint(is_prod=True)
        endpoints += self._get_endpoint(is_prod=False)
        tiles = []
        for endpoint in endpoints:
            assert endpoint.tile is not None
            tiles.append(endpoint.tile)
        return tiles

    def _prod_tile_op(self) -> Tile:
        (endpoint,) = self._get_endpoint(is_prod=True)
        assert endpoint.tile is not None
        return endpoint.tile.op

    def _cons_tiles_ops(self) -> list[Tile]:
        ops = []
        for endpoint in self._get_endpoint(is_prod=False):
            assert endpoint.tile is not None
            ops.append(endpoint.tile.op)
        return ops

    def _get_depths(self) -> int | list[int]:
        if not self._prod:
            raise ValueError(
                "Cannot return depths since prod ObjectFifoHandle is not created."
            )
        if len(self._cons) == 0:
            raise ValueError(
                "Cannot return depths since no cons ObjectFifoHandles are created."
            )
        handles = [self._prod, *self._cons]
        if not any(handle._depth_given for handle in handles):
            return self._prod.depth
        # A depth a handle is given is its end's pool. A Worker's end given
        # none takes 0, spread by its core's acquires as a single depth is.
        # Every other end keeps the fifo's depth, which is what a single depth
        # gives it: a runtime's or a link's end (no core acquires there), an
        # out-of-order end, a depth of 1, and a producer the init values fill.
        out_of_order = self._transport is not None and self._transport.out_of_order
        return [
            (
                0
                if not handle._depth_given
                and not out_of_order
                and handle.depth > 1
                and not (handle is self._prod and self._init_values is not None)
                and not isinstance(handle.endpoint, ObjectFifoLink)
                and handle.endpoint is not None
                and handle.endpoint.tile is not None
                and handle.endpoint.tile.tile_type == AIETileType.CoreTile
                else handle.depth
            )
            for handle in handles
        ]

    def _get_endpoint(self, is_prod: bool) -> list[ObjectFifoEndpoint]:
        if is_prod:
            end, handles = "prod", [self._prod] if self._prod else []
        else:
            end, handles = "cons", self._cons
        if not handles:
            raise ValueError(
                f"ObjectFifo {self.display_name!r} has no {end}() handle: take "
                "one and pass it to a Worker, a Runtime or a link"
            )
        endpoints = []
        for handle in handles:
            if handle.endpoint is None:
                raise ValueError(
                    f"ObjectFifo {self.display_name!r} has a {end}() handle that "
                    "is not passed to a Worker, a Runtime or a link"
                )
            endpoints.append(handle.endpoint)
        return endpoints

    def _check_walk_sizes(self) -> None:
        assert self._prod is not None
        link = self._prod.endpoint
        sizes = [math.prod(self.shape)]
        if isinstance(link, ObjectFifoLink):
            sizes = link._transfer_sizes(self)
        emits = math.prod(np_ndarray_type_get_shape(self.consumer_obj_type))
        # A walk over the stream pads with whole objects, not within each output.
        walks_stream = (
            isinstance(link, ObjectFifoLink) and link._walked_objects() is not None
        )
        _check_walk_size(
            self._to_stream,
            sizes,
            None if walks_stream else emits,
            f"{self.display_name} to_stream",
        )
        for con in self._cons:
            sizes = [emits]
            if isinstance(con.endpoint, ObjectFifoLink):
                sizes = con.endpoint._transfer_sizes(self)
            _check_walk_size(
                con.from_stream, sizes, emits, f"{self.display_name} from_stream"
            )

    def _forward_refusal(self, link: "ObjectFifoLink") -> str | None:
        """Return why a pool of this fifo cannot reach ``link``, or None where it can.

        It can where ``link`` forwards this fifo's objects whole into one fifo
        that one Worker reads, over the DMAs, its ends pinned to DMA channels
        and taking packets in any order as that fifo asks.

        Args:
            link: The link a consumer handle of this fifo is bound to.

        Returns:
            What about the link or its output this lowering does not build,
            or None.
        """
        if (
            link._mode != ObjectFifoLinkMode.Space
            or len(link._srcs) != 1
            or len(link._dsts) != 1
        ):
            return "it is not a forward"
        out = link._dsts[0].object_fifo
        if len(out._cons) != 1:
            return f"{out.display_name!r} has {len(out._cons)} consumers"
        reader = out._cons[0].endpoint
        if (
            reader is None
            or isinstance(reader, ObjectFifoLink)
            or reader.tile is None
            or reader.tile.tile_type != AIETileType.CoreTile
        ):
            return f"{out.display_name!r} is not read by a Worker"
        assert out._prod is not None
        asked = [
            what
            for what, given in (
                ("to_stream", out._to_stream is not None),
                ("from_stream", out._cons[0].from_stream is not None),
                ("shared_mem", out._transport == Transport.shared_mem()),
                ("plio", out._plio),
                (
                    "a stream port",
                    any(
                        h.port is not None and h.port.bundle != "DMA"
                        for h in (out._prod, out._cons[0])
                    ),
                ),
                ("delegate_tile", out._delegate_tile is not None),
                ("init_values", out._init_values is not None),
                ("repeat_count", out._repeat_count is not None),
                ("iter_count", out._iter_count is not None),
                ("consumer_obj_type", out._consumer_obj_type is not None),
                (
                    "release_strategy",
                    out._release_strategy not in (None, "cycle_buffers"),
                ),
                ("resident", out._resident is not None),
                ("disable_synchronization", out._disable_synchronization),
                ("pad_value", out._pad_value != 0),
                ("another object type", out._obj_type != self._obj_type),
            )
            if given
        ]
        if asked:
            return f"{out.display_name!r} asks for {', '.join(asked)}"
        return None

    def _reading_core(self) -> ObjectFifoEndpoint | None:
        """Return the Worker holding the producer and two or more consumer handles, if one does.

        One fifo end cannot serve several readers on one core, so such a fifo
        lowers to an ObjectFifoPool on that Worker's tile instead, with a
        whole-object segment per consumer handle there, and one a DMA drains
        to the Workers reading it elsewhere, to the runtime, and to the links
        forwarding it to one Worker each (``_forward_refusal``).

        Raises:
            NotImplementedError: If such a fifo also has another end, which a
                pool could serve but this lowering does not build yet.
            ValueError: If such a fifo asks for anything a pool on one core
                does not do: a stream walk, a transport, a port, a delegate
                tile, initial values, repeats, an iteration count, an
                asymmetric consumer type, a release strategy, resident data,
                no synchronization or padding.
        """
        assert self._prod is not None
        core = self._prod.endpoint
        readers = [con for con in self._cons if con.endpoint is core]
        if (
            len(readers) < 2
            or core is None
            or isinstance(core, ObjectFifoLink)
            or core.tile is None
            or core.tile.tile_type != AIETileType.CoreTile
        ):
            return None
        for con in self._cons:
            end = con.endpoint
            if end is core:
                continue
            if isinstance(end, ObjectFifoLink):
                reason = self._forward_refusal(end)
            elif end is None or end.tile is None:
                reason = "it is not bound to a tile"
            elif end.tile.tile_type not in (
                AIETileType.CoreTile,
                AIETileType.ShimNOCTile,
                AIETileType.ShimPLTile,
            ):
                reason = f"it is on a {end.tile.tile_type}"
            else:
                reason = None
            if reason is not None:
                raise NotImplementedError(
                    f"ObjectFifo {self.display_name!r} is read {len(readers)} times "
                    f"by {core}, which writes it, so it lowers to a pool on that "
                    f"core's tile, which is not yet built with another end reading "
                    f"it, as {end} does: {reason}"
                )
        handles = [self._prod, *self._cons]
        asked = [
            what
            for what, given in (
                ("to_stream", self._to_stream is not None),
                ("from_stream", any(con.from_stream is not None for con in self._cons)),
                ("transport", self._transport is not None),
                ("plio", self._plio),
                ("port", any(handle.port is not None for handle in handles)),
                # The writer's own tile is where the pool sits anyway.
                (
                    "delegate_tile",
                    self._delegate_tile is not None
                    and self._delegate_tile is not core.tile
                    and (
                        self._delegate_tile.col is None
                        or (self._delegate_tile.col, self._delegate_tile.row)
                        != (core.tile.col, core.tile.row)
                    ),
                ),
                ("init_values", self._init_values is not None),
                ("repeat_count", self._repeat_count is not None),
                ("iter_count", self._iter_count is not None),
                ("consumer_obj_type", self._consumer_obj_type is not None),
                (
                    "release_strategy",
                    self._release_strategy not in (None, "cycle_buffers"),
                ),
                ("resident", self._resident is not None),
                ("disable_synchronization", self._disable_synchronization),
                ("pad_value", self._pad_value != 0),
            )
            if given
        ]
        if asked:
            raise ValueError(
                f"ObjectFifo {self.display_name!r} is read {len(readers)} times "
                f"by {core}, which writes it, so it lowers to a pool on that "
                f"core's tile, which takes no {', '.join(asked)}"
            )
        return core

    def resolve(
        self,
        loc: ir.Location | None = None,
        ip: ir.InsertionPoint | None = None,
    ) -> None:
        # The output of a forward a pooled fifo reaches is built with that
        # fifo's pool, whichever of the two resolves first.
        link = self._prod.endpoint if self._prod is not None else None
        if (
            not self._resolving
            and isinstance(link, ObjectFifoLink)
            and len(link._srcs) == 1
            and link._srcs[0].object_fifo._reading_core() is not None
        ):
            link._srcs[0].object_fifo.resolve(loc=loc, ip=ip)
            return
        if not self._resolving:
            self._resolving = True
            assert self.name is not None
            core = self._reading_core()
            if core is not None:
                assert self._prod is not None and core.tile is not None
                fifo_loc = ir.Location.name(
                    iron_name(self.name), childLoc=loc or self._site.location()
                )
                elems = math.prod(self.shape)
                apart = [
                    (index, con)
                    for index, con in enumerate(self._cons)
                    if con.endpoint is not core
                ]
                # The Workers elsewhere share one whole-object segment, which a
                # DMA broadcasts to a pool on each of their tiles.
                broadcast = [PoolSegment(elems)] if apart else []
                segments = {
                    index: PoolSegment(elems)
                    for index, con in enumerate(self._cons)
                    if con.endpoint is core
                }
                pool = ObjectFifoPool(
                    self._obj_type,
                    tile=core.tile,
                    depth=max(
                        h.depth for h in [self._prod, *self._cons] if h.endpoint is core
                    ),
                    name=self.name,
                    segments=[*broadcast, *segments.values()],
                )
                self._prod._pool_handle = pool.prod(name=f"{self.name}__prod")
                for index, segment in segments.items():
                    self._cons[index]._pool_handle = pool.cons(
                        [segment], name=f"{self.name}__cons{index}"
                    )
                for handle in pool.handles:
                    handle.endpoint = core
                    handle.resolve(loc=fifo_loc, ip=ip)
                if not apart:
                    return
                sender = pool.dma(
                    ObjectFifoRole.Drain, f"{self.name}__prod__dma", broadcast
                )
                sender.resolve(loc=fifo_loc, ip=ip)
                receivers = []
                for index, con in apart:
                    receiver_name = f"{self.name}__cons{index}__dma"
                    if isinstance(con.endpoint, ObjectFifoLink):
                        link = con.endpoint
                        out = link._dsts[0].object_fifo
                        reader = out._cons[0]
                        assert link.tile is not None and out.name is not None
                        assert out._prod is not None
                        far_end = reader.endpoint
                        assert far_end is not None and far_end.tile is not None
                        # The link's pool on its tile takes this fifo's objects
                        # and sends them on as the output's.
                        hop = ObjectFifoPool(
                            self._obj_type,
                            tile=link.tile,
                            depth=max(con.depth, link._dsts[0].depth),
                            name=f"{self.name}__cons{index}__pool",
                        )
                        receiver = hop.dma(ObjectFifoRole.Fill, receiver_name)
                        receiver.resolve(loc=fifo_loc, ip=ip)
                        receivers.append(receiver.name)
                        out_of_order = (
                            out._transport is not None and out._transport.out_of_order
                        )
                        out_loc = ir.Location.name(
                            iron_name(out.name), childLoc=loc or out._site.location()
                        )
                        sent = hop.dma(
                            ObjectFifoRole.Drain,
                            f"{out.name}__prod__dma",
                            channel=(
                                out._prod.port.channel
                                if out._prod.port is not None
                                else None
                            ),
                            out_of_order=out_of_order,
                        )
                        sent.resolve(loc=out_loc, ip=ip)
                        far = ObjectFifoPool(
                            out._obj_type,
                            tile=far_end.tile,
                            depth=reader.depth,
                            name=f"{out.name}__cons__pool",
                        )
                        taken = far.dma(
                            ObjectFifoRole.Fill,
                            f"{out.name}__cons__dma",
                            channel=(
                                reader.port.channel if reader.port is not None else None
                            ),
                            out_of_order=out_of_order,
                        )
                        taken.resolve(loc=out_loc, ip=ip)
                        reader._pool_handle = far.cons(name=f"{out.name}__cons")
                        reader._pool_handle.endpoint = far_end
                        reader._pool_handle.resolve(loc=out_loc, ip=ip)
                        packet = (
                            out._transport.packet
                            if out._transport is not None
                            else None
                        )
                        route(
                            [sent.name],
                            [taken.name],
                            packet=(
                                ir.Attribute.parse(str(packet))
                                if packet is not None
                                else None
                            ),
                            loc=out_loc,
                            ip=ip,
                        )
                        out._resolving = True
                        continue
                    end = con.endpoint
                    assert end is not None and end.tile is not None
                    if end.tile.tile_type != AIETileType.CoreTile:
                        # The runtime drains a shim end by its name, which the
                        # split would give the fifo's runtime tasks.
                        route_endpoint(
                            receiver_name,
                            end.tile.op,
                            WireBundle.DMA,
                            fifo_name=self.name,
                            loc=fifo_loc,
                            ip=ip,
                        )
                        receivers.append(receiver_name)
                        con._shim_symbol = receiver_name
                        continue
                    # A Worker reading the fifo several times takes it into one
                    # pool, a whole-object segment per handle, built with its
                    # first.
                    group = [(i, c) for i, c in apart if c.endpoint is end]
                    if group[0][1] is not con:
                        continue
                    far_segments = [PoolSegment(elems) for _ in group]
                    far = ObjectFifoPool(
                        self._obj_type,
                        tile=end.tile,
                        depth=max(c.depth for _, c in group),
                        name=f"{self.name}__cons{index}__pool",
                        segments=far_segments,
                    )
                    receiver = far.dma(ObjectFifoRole.Fill, receiver_name)
                    receiver.resolve(loc=fifo_loc, ip=ip)
                    receivers.append(receiver.name)
                    for (i, c), segment in zip(group, far_segments):
                        c._pool_handle = far.cons(
                            [segment], name=f"{self.name}__cons{i}"
                        )
                        c._pool_handle.endpoint = end
                        c._pool_handle.resolve(loc=fifo_loc, ip=ip)
                route([sender.name], receivers, loc=fifo_loc, ip=ip)
                return
            self._check_walk_sizes()
            from_stream_per_cons = [con.from_stream for con in self._cons]

            consumer_datatype = (
                np_ndarray_type_to_memref_type(self._consumer_obj_type)
                if self._consumer_obj_type is not None
                else None
            )
            if self._resident is not None:
                buffer(
                    tile=self._prod_tile_op(),
                    datatype=np_ndarray_type_to_memref_type(self._obj_type),
                    name=f"{self.name}_resident",
                    resident=self._resident.declare(ip),
                    loc=loc or self._site.location(),
                    ip=ip,
                )
            op = object_fifo(
                self.name,
                self._prod_tile_op(),
                self._cons_tiles_ops(),
                self._get_depths(),
                np_ndarray_type_to_memref_type(self._obj_type),
                dimensionsToStream=self._to_stream,
                dimensionsFromStreamPerConsumer=from_stream_per_cons,
                plio=self._plio,
                padValue=(
                    pack_pad_value(
                        self._pad_value,
                        np.dtype(np_ndarray_type_get_dtype(self._obj_type)).itemsize,
                    )
                    if self._pad_value
                    else None
                ),
                iter_count=self._iter_count,
                disable_synchronization=self._disable_synchronization or None,
                transport=self._transport,
                initValues=self._init_values,
                consumer_datatype=consumer_datatype,
                loc=ir.Location.name(
                    iron_name(self.name), childLoc=loc or self._site.location()
                ),
                ip=ip,
            )
            self._op = op

            if self._repeat_count is not None:
                op.set_repeat_count(self._repeat_count)

            if self._prod is not None and self._prod.port is not None:
                op.set_prod_port(self._prod.port)
            cons_ports = [con.port for con in self._cons]
            if any(p is not None for p in cons_ports):
                op.set_cons_ports(cons_ports)

            if self._release_strategy is not None:
                op.set_release_strategy(self._release_strategy)

            if self._resident is not None:
                op.operation.attributes["resident"] = self._resident.declare(ip)

            # Shared-memory delegate: redirect the fifo's buffer pool to a tile
            # whose memory module is shared with both prod and cons. See the
            # delegate_tile docstring on ObjectFifo for the constraint.
            if self._delegate_tile is not None:
                op.allocate(self._delegate_tile.op)

            assert self._prod is not None
            if isinstance(self._prod.endpoint, ObjectFifoLink):
                self._prod.endpoint.resolve()
            for con in self._cons:
                if isinstance(con.endpoint, ObjectFifoLink):
                    con.endpoint.resolve()

    def _acquire(
        self,
        port: ObjectFifoPort,
        num_elem: int,
        pool_handle: ObjectFifoPoolHandle | None,
    ):
        if num_elem < 1:
            raise ValueError("Must consume at least one element")
        if (recording := active_recording()) is not None:
            recording.acquired(self, port, num_elem)
        if pool_handle is not None:
            return pool_handle.acquire(num_elem)
        return self.op.acquire(port, num_elem)

    def _release(
        self,
        port: ObjectFifoPort,
        num_elem: int,
        pool_handle: ObjectFifoPoolHandle | None,
        *,
        assume_queue_space: bool = False,
    ):
        if num_elem < 1:
            raise ValueError("Must produce at least one element")
        if (recording := active_recording()) is not None:
            recording.released(self, port, num_elem)
        if pool_handle is not None:
            pool_handle.release(num_elem, assume_queue_space=assume_queue_space)
            return
        self.op.release(port, num_elem, assume_queue_space=assume_queue_space)


class ObjectFifoHandle(PerDeviceConfigurationResolvable):
    """A handle to an [`ObjectFifo`][aie.iron.ObjectFifo], of type *producer* or *consumer*.

    Producer and consumer handles are what [`Worker`][aie.iron.Worker] core
    functions call [`acquire`][aie.iron.dataflow.objectfifo.ObjectFifoHandle.acquire]
    and [`release`][aie.iron.dataflow.objectfifo.ObjectFifoHandle.release] on to
    move data through the fifo. Obtain them via
    [`ObjectFifo.prod()`][aie.iron.dataflow.objectfifo.ObjectFifo.prod] and
    [`ObjectFifo.cons()`][aie.iron.dataflow.objectfifo.ObjectFifo.cons].
    """

    def __init__(
        self,
        of: ObjectFifo,
        is_prod: bool,
        depth: int | None = None,
        from_stream: TensorAccessPattern | None = None,
        port: Port | None = None,
        tile: Tile | None = None,
    ):
        """Construct an ObjectFifoHandle.

        Args:
            of (ObjectFifo): The ObjectFifo to construct the handle for.
            is_prod (bool): Whether the handle should be producer or consumer handle.
            depth (int | None, optional): The depth of the ObjectFifo at this endpoint. Defaults to None.
            from_stream (TensorAccessPattern | None, optional): This consumer's own walk into its object. Only valid for consumer handles. Defaults to None.
            port (Port | None, optional): What drives this end (see prod()/cons()). Defaults to None.
            tile (Tile | None, optional): Shim tile for a runtime-driven endpoint (see prod()/cons()). Defaults to None.

        Raises:
            ValueError: Arguments are validated.
        """
        self._depth_given = depth is not None
        if depth is None:
            if of.depth:
                depth = of.depth
            else:
                raise ValueError(
                    "Must specify either ObjectFifoHandle depth or ObjectFifo default depth; both are None."
                )
        if depth < 1:
            raise ValueError(f"Depth must be > 0 but is {depth}")
        self._fifo_port: ObjectFifoPort = (
            ObjectFifoPort.Produce if is_prod else ObjectFifoPort.Consume
        )
        from_stream = _object_walk(from_stream, "from_stream")
        if is_prod and from_stream is not None:
            raise ValueError("Can only specify from_stream for cons handles")
        elif not is_prod and from_stream is None:
            from_stream = of.from_stream_per_cons

        self._is_prod = is_prod
        self._object_fifo = of
        self._depth = depth
        self._end_port = port
        self._shim_tile = tile
        self._endpoint = None
        self._from_stream = from_stream
        # Set when the fifo lowers to a pool, one this handle reaches it through.
        self._pool_handle: ObjectFifoPoolHandle | None = None
        # Set when the fifo lowers to a pool, the shim end a runtime task names.
        self._shim_symbol: str | None = None

    def acquire(
        self,
        num_elem: int,
    ) -> list:
        """Acquire access to some elements of the ObjectFifo, using ObjectFifo synchronization to moderate access.

        Args:
            num_elem (int): Number of elements to acquire. If some elements are already
                acquired, only the additional elements needed to reach a total of
                ``num_elem`` are acquired.

        Raises:
            ValueError: Number of elements cannot exceed ObjectFifo depth.

        Returns:
            An indexable handle to the acquired elements: a single element when ``num_elem == 1``, or an indexable view when ``num_elem > 1``.
        """
        if self._depth < num_elem:
            raise ValueError(
                f"Number of elements to acquire {num_elem} must be smaller than depth {self._depth}"
            )
        return self._object_fifo._acquire(self._fifo_port, num_elem, self._pool_handle)

    def release(
        self,
        num_elem: int,
        *,
        assume_queue_space: bool = False,
    ) -> None:
        """Release access to some elements of the ObjectFifo, allowing the other endpoint of the ObjectFifo to acquire them.

        Args:
            num_elem (int): Number of elements to release.
            assume_queue_space (bool): Assert that every DMA queue push generated
                by this release has room, omitting its queue-space polling.
                Applies to sending tasks and out-of-order receive replenishment.
                Buffer synchronization and the pushes remain. The programmer
                must guarantee room on every execution; a full queue can discard
                a task and prevent progress. Defaults to False.

        Raises:
            ValueError: Number of elements cannot exceed ObjectFifo depth.
        """
        if self._depth < num_elem:
            raise ValueError(
                f"Number of elements to release {num_elem} must be smaller than depth {self._depth}"
            )
        self._object_fifo._release(
            self._fifo_port,
            num_elem,
            self._pool_handle,
            assume_queue_space=assume_queue_space,
        )

    @property
    def object_fifo(self) -> ObjectFifo:
        """The ``ObjectFifo`` this is an end of."""
        return self._object_fifo

    @property
    def name(self) -> str | None:
        """The name, or None until its DeviceConfiguration assigns one."""
        return self._object_fifo.name

    def _derived_name(self, suffix: str) -> str | None:
        name = self._object_fifo.name
        return None if name is None else name + suffix

    @property
    def port(self) -> Port | None:
        """What drives this handle's end, or None for a DMA channel allocation picks."""
        return self._end_port

    @property
    def op(self) -> ObjectFifoCreateOp:
        return self._object_fifo.op

    @property
    def obj_type(self) -> type[np.ndarray]:
        """The per-buffer type of the ObjectFifo."""
        return self._object_fifo.obj_type

    @property
    def shape(self) -> Sequence[int]:
        """The per-buffer shape of the ObjectFifo."""
        return self._object_fifo.shape

    @property
    def dtype(self) -> type[NpuDType]:
        """The per-element datatype of the ObjectFifo."""
        return self._object_fifo.dtype

    @property
    def handle_type(self) -> str:
        """A string referencing the type of this ObjectFifoHandle."""
        if self._is_prod:
            return "prod"
        return "cons"

    @property
    def depth(self) -> int:
        """The depth of this ObjectFifoHandle."""
        return self._depth

    @property
    def from_stream(self) -> TensorAccessPattern | None:
        """How this consumer's DMA writes the stream into its object; None for a linear walk."""
        if self._is_prod:
            raise ValueError("prod ObjectFifoHandles cannot have from_stream")
        return self._from_stream

    @property
    def endpoint(self) -> ObjectFifoEndpoint | None:
        """The endpoint of this ObjectFifoHandle."""
        return self._endpoint

    def __str__(self) -> str:
        my_str = f"ObjectFifoHandle({self.handle_type}, {self.depth}, "
        if not self._is_prod:
            my_str += f"{self.from_stream}, "
        my_str += f"{self._object_fifo})"
        return my_str

    @endpoint.setter
    def endpoint(self, endpoint: ObjectFifoEndpoint) -> None:
        if self._endpoint and self._endpoint != endpoint:
            raise ValueError(
                f"Endpoint already set for ObjectFifoHandle {self._object_fifo.display_name}.{self.handle_type}: "
                f"Set to {self._endpoint}, trying to set to {endpoint}"
            )
        self._endpoint = endpoint

    def _emit_transfer(
        self,
        rt_data,
        tap,
        wait: bool,
        packet: tuple[int, int] | None,
        offset_parameter: ScratchpadParameter | str | None,
        group,
        managed=True,
        length_parameter: ScratchpadParameter | str | None = None,
        length_unit: int | None = None,
        repeat_parameter: ScratchpadParameter | str | None = None,
        out_of_order_id: int | None = None,
        burst_length: int = 0,
        taps: Sequence[TensorAccessPattern] | None = None,
    ):
        """Shared body for fill()/drain().

        Bind the shim endpoint, register the fifo with the active runtime
        sequence, then emit the transfer on the shim allocation this fifo's name
        declares. Returns a [`Task`][aie.iron.runtime.dmataskhandle.Task] handle to
        the transfer (carry it as a ``range_`` iter_arg;
        ``.free()``/``.await_()`` it). See ``emit_shim_transfer`` for the
        arguments.

        Lazy imports break the runtime<->dataflow import cycle.
        """
        from ..runtime._context import active_sequence
        from ..runtime.dmatask import emit_shim_transfer
        from ..runtime.endpoint import RuntimeEndpoint

        # The endpoint is normally bound eagerly when this handle is registered in
        # Runtime fn_args (using its prod()/cons() tile); bind it here too so a
        # handle used only via fill/drain still gets a shim endpoint.
        if self._endpoint is None:
            self.endpoint = RuntimeEndpoint(self._shim_tile)
        active_sequence().note_fifo(self)
        if (recording := active_recording()) is not None:
            for walk in (
                [rt_data.default_tap() if tap is None else tap]
                if taps is None
                else taps
            ):
                recording.transferred(
                    self,
                    walk,
                    length_parameter is not None or repeat_parameter is not None,
                )

        assert self.name is not None
        return emit_shim_transfer(
            self._shim_symbol or self.name,
            rt_data,
            tap=tap,
            wait=wait,
            packet=packet,
            offset_parameter=offset_parameter,
            group=group,
            managed=managed,
            length_parameter=length_parameter,
            length_unit=length_unit,
            repeat_parameter=repeat_parameter,
            out_of_order_id=out_of_order_id,
            burst_length=burst_length,
            taps=None if taps is None else list(taps),
        )

    def fill(
        self,
        source,
        tap=None,
        wait: bool = False,
        packet: tuple[int, int] | None = None,
        offset_parameter: ScratchpadParameter | str | None = None,
        group=None,
        managed: bool = True,
        length_parameter: ScratchpadParameter | str | None = None,
        length_unit: int | None = None,
        repeat_parameter: ScratchpadParameter | str | None = None,
        out_of_order_id: int | None = None,
        burst_length: int = 0,
        taps: Sequence[TensorAccessPattern] | None = None,
    ):
        """Fill this producer ObjectFifo with data from the ``source`` runtime buffer.

        An ``out_of_order`` fifo requires ``out_of_order_id`` to select its
        receiving buffer. Each packet must contain exactly one receiving
        object's bytes, with a statically known length. Task repetitions reuse
        the same ID; use separate fills to cycle through receiving buffers.

        Call from within a [`Runtime`][aie.iron.Runtime] sequence body on a producer
        handle. See ``_emit_transfer`` for the shared arguments; returns a
        [`Task`][aie.iron.runtime.dmataskhandle.Task] handle to the transfer.
        ``taps``, in place of ``tap``, moves each walk in turn as one task of
        chained buffer descriptors (``emit_shim_transfer``).
        """
        if not self._is_prod:
            raise ValueError("fill() is only valid on a producer ObjectFifoHandle")

        transport = self._object_fifo._transport
        if transport and transport.out_of_order:
            from ...dialects.aiex import shim_dims
            from ..runtime.data import RuntimeData

            if out_of_order_id is None:
                raise ValueError(
                    f"ObjectFifo '{self.name}' is out_of_order, so each fill names "
                    "the buffer it lands in: pass out_of_order_id"
                )
            if not isinstance(source, RuntimeData):
                raise ValueError(f"Expected a RuntimeData source/dest, got {source}")
            if length_parameter is not None:
                raise ValueError("out_of_order fill does not support length_parameter")
            if tap is None:
                tap = source.default_tap()
            _, sizes, _ = shim_dims(tap)
            # Outer dimensions repeat the BD; the last three size each packet.
            packet_sizes = sizes[-3:]
            if not all(isinstance(s, (int, np.integer)) for s in packet_sizes):
                raise ValueError("out_of_order fill requires a static packet length")

            def element_bytes(dtype):
                return (
                    dtype.block_bytes
                    if is_block_float(dtype)
                    else np.dtype(dtype).itemsize
                )

            packet_bytes = math.prod(packet_sizes) * element_bytes(source.dtype)
            obj_type = self._object_fifo.consumer_obj_type
            object_bytes = math.prod(
                np_ndarray_type_get_shape(obj_type)
            ) * element_bytes(np_ndarray_type_get_dtype(obj_type))
            if packet_bytes != object_bytes:
                raise ValueError(
                    f"out_of_order fill sends {packet_bytes} bytes per packet, but "
                    f"one receiving object requires {object_bytes} bytes; "
                    "use an object-sized tap and a separate fill for each destination ID"
                )
        return self._emit_transfer(
            source,
            tap,
            wait,
            packet,
            offset_parameter,
            group,
            managed,
            length_parameter,
            length_unit,
            repeat_parameter,
            out_of_order_id,
            burst_length,
            taps,
        )

    def drain(
        self,
        dest,
        tap=None,
        wait: bool = False,
        packet: tuple[int, int] | None = None,
        offset_parameter: ScratchpadParameter | str | None = None,
        group=None,
        managed: bool = True,
        length_parameter: ScratchpadParameter | str | None = None,
        length_unit: int | None = None,
        repeat_parameter: ScratchpadParameter | str | None = None,
        burst_length: int = 0,
        taps: Sequence[TensorAccessPattern] | None = None,
    ):
        """Drain this consumer ObjectFifo, writing data to the ``dest`` runtime buffer.

        Call from within a [`Runtime`][aie.iron.Runtime] sequence body on a consumer
        handle. See ``_emit_transfer`` for the shared arguments; returns a
        [`Task`][aie.iron.runtime.dmataskhandle.Task] handle to the transfer.
        ``taps``, in place of ``tap``, moves each walk in turn as one task of
        chained buffer descriptors (``emit_shim_transfer``).
        """
        if self._is_prod:
            raise ValueError("drain() is only valid on a consumer ObjectFifoHandle")

        return self._emit_transfer(
            dest,
            tap,
            wait,
            packet,
            offset_parameter,
            group,
            managed,
            length_parameter,
            length_unit,
            repeat_parameter,
            burst_length=burst_length,
            taps=taps,
        )

    def all_of_endpoints(self) -> list[ObjectFifoEndpoint]:
        """All endpoints belonging to an ObjectFifo."""
        return self._object_fifo._get_endpoint(
            is_prod=True
        ) + self._object_fifo._get_endpoint(is_prod=False)

    def join(
        self,
        offsets: list[int],
        tile: Tile | None = AnyMemTile,
        depths: list[int] | None = None,
        obj_types: list[type[np.ndarray]] | None = None,
        names: Sequence[str | None] | None = None,
        to_stream: Sequence[TensorAccessPattern | None] | None = None,
        from_stream: Sequence[TensorAccessPattern | None] | None = None,
        plio: bool = False,
        repeat_counts: Sequence[int | None] | None = None,
    ) -> list[ObjectFifo]:
        """Construct multiple ObjectFifos which feed data into a ObjectFifoHandle.

        Note that this function is only valid for producer ObjectFifoHandles.

        Args:
            offsets (list[int]): Offsets into the current producer, each corresponding to a new consumer.
            tile (Tile, optional): The tile where the Join operation occurs. Also accepts None (treated as AnyMemTile). Defaults to AnyMemTile.
            depths (list[int] | None, optional): The depth of each new ObjectFifo. Defaults to None.
            obj_types (list[type[np.ndarray]], optional): The type of the buffers corresponding to each new ObjectFifo. Defaults to None.
            names (Sequence[str | None] | None, optional): The name of each new ObjectFifo. If not given,
                each is named after this one, or by the Program if this one is unnamed.
                Defaults to None.
            to_stream (Sequence[TensorAccessPattern | None] | None, optional): Each new ObjectFifo's
                ``to_stream``. Defaults to None.
            from_stream (Sequence[TensorAccessPattern | None] | None, optional): Each new
                ObjectFifo consumer's ``from_stream``. Defaults to None.
            plio (bool, optional): Set plio on each new ObjectFifo. Defaults to False.
            repeat_counts (Sequence[int | None] | None, optional): Per-sub-fifo MemTile DMA repeat count (see ObjectFifo.repeat_count). Defaults to None.

        Raises:
            ValueError: Arguments are validated

        Returns:
            list[ObjectFifo]: A list of newly constructed ObjectFifos whose consumers are used in this join() operation.
        """
        if not self._is_prod:
            raise ValueError(f"Cannot join() a {self.handle_type} ObjectFifoHandle")
        num_subfifos = len(offsets)
        if depths is None:
            depths = [self.depth] * num_subfifos
        elif len(depths) != num_subfifos:
            raise ValueError("Number of depths does not match number of offsets")

        if obj_types is None:
            obj_types = [self._object_fifo.obj_type] * num_subfifos
        elif len(obj_types) != num_subfifos:
            raise ValueError("Number of obj_types does not match number of offsets")

        if names is None:
            names = [self._derived_name(f"_join{i}") for i in range(num_subfifos)]
        elif len(names) != num_subfifos:
            raise ValueError("Number of names does not match number of offsets")

        if to_stream is None:
            to_stream = [None] * num_subfifos
        elif len(to_stream) != num_subfifos:
            raise ValueError(
                "Number of dims to stream does not match number of offsets"
            )

        if from_stream is None:
            from_stream = [None] * num_subfifos
        elif len(from_stream) != num_subfifos:
            raise ValueError("Number of from_stream does not match number of offsets")

        if repeat_counts is None:
            repeat_counts = [None for _ in range(num_subfifos)]
        elif len(repeat_counts) != num_subfifos:
            raise ValueError("Number of repeat_counts does not match number of offsets")

        # Create subfifos
        subfifos = []
        for i in range(num_subfifos):
            subfifos.append(
                ObjectFifo(
                    obj_types[i],
                    name=names[i],
                    depth=depths[i],
                    to_stream=to_stream[i],
                    plio=plio,
                    repeat_count=repeat_counts[i],
                )
            )

        subfifo_cons = [
            s.cons(from_stream=from_stream[i]) for i, s in enumerate(subfifos)
        ]
        _ = ObjectFifoLink(subfifo_cons, self, tile, offsets, [])
        return subfifos

    def merge(
        self,
        num_inputs: int,
        tile: Tile | None = AnyMemTile,
        depths: list[int] | None = None,
        names: Sequence[str | None] | None = None,
        transports: Sequence[Transport | str | None] | None = None,
    ) -> list[ObjectFifo]:
        """Construct ObjectFifos that take turns feeding whole objects into this producer.

        Unlike join(), where each input fills a slice of every object, each
        input here sends whole objects of this fifo's type, and they share one
        channel at the link tile through one packet-switched fan-in route.
        Objects arrive in whatever order the inputs send them. Only valid for
        producer ObjectFifoHandles.

        Args:
            num_inputs (int): How many ObjectFifos take turns; at least two.
            tile (Tile, optional): The tile where the merge occurs. Also accepts
                None (treated as AnyMemTile). Defaults to AnyMemTile.
            depths (list[int] | None, optional): The depth of each new
                ObjectFifo. Defaults to this handle's depth.
            names (Sequence[str | None] | None, optional): The name of each new
                ObjectFifo. Defaults to this one's name with ``_merge{i}``.
            transports (Sequence[Transport | str | None] | None, optional): Each
                new ObjectFifo's transport, for example to pin the packet header
                they share. Defaults to None.

        Raises:
            ValueError: Arguments are validated.

        Returns:
            list[ObjectFifo]: The new ObjectFifos whose consumers feed this merge.
        """
        if not self._is_prod:
            raise ValueError(f"Cannot merge() a {self.handle_type} ObjectFifoHandle")
        subfifos = self._turn_fifos("merge", num_inputs, depths, names, transports)
        _ = ObjectFifoLink(
            [s.cons() for s in subfifos],
            self,
            tile,
            mode=ObjectFifoLinkMode.Time,
        )
        return subfifos

    def dispatch(
        self,
        num_outputs: int,
        tile: Tile | None = AnyMemTile,
        depths: list[int] | None = None,
        names: Sequence[str | None] | None = None,
        transports: Sequence[Transport | str | None] | None = None,
    ) -> list[ObjectFifo]:
        """Construct ObjectFifos that take turns receiving this consumer's objects.

        Unlike split(), where each output takes a slice of every object, object
        k goes whole to output k mod `num_outputs`, over one channel at the
        link tile and one packet-switched route per output. Each output has one
        consumer. Only valid for consumer ObjectFifoHandles.

        Args:
            num_outputs (int): How many ObjectFifos take turns; at least two.
            tile (Tile, optional): The tile where the dispatch occurs. Also
                accepts None (treated as AnyMemTile). Defaults to AnyMemTile.
            depths (list[int] | None, optional): The depth of each new
                ObjectFifo. Defaults to this handle's depth.
            names (Sequence[str | None] | None, optional): The name of each new
                ObjectFifo. Defaults to this one's name with ``_dispatch{i}``.
            transports (Sequence[Transport | str | None] | None, optional): Each
                new ObjectFifo's transport, for example to pin its turn's packet
                header. Defaults to None.

        Raises:
            ValueError: Arguments are validated.

        Returns:
            list[ObjectFifo]: The new ObjectFifos whose producers take the turns.
        """
        if self._is_prod:
            raise ValueError(f"Cannot dispatch() a {self.handle_type} ObjectFifoHandle")
        subfifos = self._turn_fifos("dispatch", num_outputs, depths, names, transports)
        _ = ObjectFifoLink(
            self,
            [s.prod() for s in subfifos],
            tile,
            mode=ObjectFifoLinkMode.Time,
        )
        return subfifos

    def _turn_fifos(
        self,
        what: str,
        count: int,
        depths: list[int] | None,
        names: Sequence[str | None] | None,
        transports: Sequence[Transport | str | None] | None,
    ) -> list[ObjectFifo]:
        """Build the ObjectFifos of a merge or dispatch, one per turn."""
        if count < 2:
            raise ValueError(f"{what}() takes turns between at least two fifos")
        for given, label in (
            (depths, "depths"),
            (names, "names"),
            (transports, "transports"),
        ):
            if given is not None and len(given) != count:
                raise ValueError(f"{what}() got {len(given)} {label} for {count} fifos")
        depths = [self.depth] * count if depths is None else list(depths)
        names = names or [self._derived_name(f"_{what}{i}") for i in range(count)]
        transports = transports or [None] * count
        return [
            ObjectFifo(
                self._object_fifo.obj_type,
                name=names[i],
                depth=depths[i],
                transport=transports[i],
            )
            for i in range(count)
        ]

    def split(
        self,
        offsets: list[int],
        tile: Tile | None = AnyMemTile,
        depths: list[int] | None = None,
        obj_types: list[type[np.ndarray]] | None = None,
        names: Sequence[str | None] | None = None,
        to_stream: Sequence[TensorAccessPattern | None] | None = None,
        from_stream: Sequence[TensorAccessPattern | None] | None = None,
        plio: bool = False,
        repeat_counts: Sequence[int | None] | None = None,
        pad_value: list[int] | None = None,
        ports: Sequence[Port | None] | None = None,
    ) -> list[ObjectFifo]:
        """Split the data from an ObjectFifoConsumer handle by sending it to producers in N newly constructed ObjectFifos.

        Note this operation is only valid for ObjectFifoHandles of type consumer.

        Args:
            offsets (list[int]): The offset into the current consumer for each new ObjectFifo producer.
            tile (Tile, optional): The tile where the Split operation takes place. Also accepts None (treated as AnyMemTile). Defaults to AnyMemTile.
            depths (list[int] | None, optional): The depth of each new ObjectFifo. Defaults to None.
            obj_types (list[type[np.ndarray]], optional): The buffer type of each new ObjectFifo. Defaults to None.
            names (Sequence[str | None] | None, optional): The name of each new ObjectFifo. If not given,
                each is named after this one, or by the Program if this one is unnamed.
                Defaults to None.
            to_stream (Sequence[TensorAccessPattern | None] | None, optional): Each new ObjectFifo's
                ``to_stream``; a padded one pads that output. A split into one
                fifo at offset 0 is a ``forward()``, whose ``to_stream`` may
                also walk the whole stream (overlapping windows; see
                ``forward()``). Defaults to None.
            from_stream (Sequence[TensorAccessPattern | None] | None, optional): Each new
                ObjectFifo's ``from_stream_per_cons``. Defaults to None.
            plio (bool, optional): Set plio on each new ObjectFifo. Defaults to False.
            repeat_counts (Sequence[int | None] | None, optional): Per-sub-fifo MemTile DMA repeat count (see ObjectFifo.repeat_count). Defaults to None.
            pad_value (list[int] | None, optional): Per-sub-fifo per-element pad fill value (see ObjectFifo.pad_value). Defaults to None.

            ports (Sequence[Port | None] | None, optional): What drives each output
                ObjectFifo's producer end, one per output, such as ``Port.dma(1)``.
                split() builds those producer handles itself, so this is the
                only place to say it. Defaults to None (all compiler-assigned).

        Raises:
            ValueError: Arguments are validated.

        Returns:
            list[ObjectFifo]: A list of newly constructed ObjectFifos whose producers are used in this split() operation.
        """
        if self._is_prod:
            raise ValueError(f"Cannot split() a {self.handle_type} ObjectFifoHandle")
        num_subfifos = len(offsets)
        if depths is None:
            depths = [self.depth] * num_subfifos
        elif len(depths) != num_subfifos:
            raise ValueError("Number of depths does not match number of offsets")

        if obj_types is None:
            obj_types = [self._object_fifo.obj_type] * num_subfifos
        elif len(obj_types) != num_subfifos:
            raise ValueError("Number of obj_types does not match number of offsets")

        if names is None:
            names = [self._derived_name(f"_split{i}") for i in range(num_subfifos)]
        elif len(names) != num_subfifos:
            raise ValueError("Number of names does not match number of offsets")

        if to_stream is None:
            to_stream = [None] * num_subfifos
        elif len(to_stream) != num_subfifos:
            raise ValueError(
                "Number of to_stream arrays does not match number of offsets"
            )

        if from_stream is None:
            from_stream = [None] * num_subfifos
        elif len(from_stream) != num_subfifos:
            raise ValueError(
                "Number of from_stream arrays does not match number of offsets"
            )

        if repeat_counts is None:
            repeat_counts = [None for _ in range(num_subfifos)]
        elif len(repeat_counts) != num_subfifos:
            raise ValueError("Number of repeat_counts does not match number of offsets")

        if pad_value is None:
            pad_value = [0 for _ in range(num_subfifos)]
        elif len(pad_value) != num_subfifos:
            raise ValueError("Number of pad_value does not match number of offsets")

        # Create subfifos
        subfifos = []
        for i in range(num_subfifos):
            subfifos.append(
                ObjectFifo(
                    obj_types[i],
                    name=names[i],
                    depth=depths[i],
                    to_stream=to_stream[i],
                    from_stream_per_cons=from_stream[i],
                    plio=plio,
                    repeat_count=repeat_counts[i],
                    pad_value=pad_value[i],
                )
            )

        # Create link and set it as endpoints
        pinned: list[Port | None] = (
            [None] * len(subfifos) if ports is None else list(ports)
        )
        if len(pinned) != len(subfifos):
            raise ValueError(
                f"split() got {len(pinned)} ports for {len(subfifos)} "
                "outputs; give one per output or none at all."
            )
        # A subfifo's producer handle is built here, so a caller wanting its
        # port pinned has nowhere else to say it -- prod() refuses to re-pin.
        subfifo_prods = [s.prod(port=p) for s, p in zip(subfifos, pinned)]
        _ = ObjectFifoLink(self, subfifo_prods, tile, [], offsets)
        return subfifos

    def forward(
        self,
        tile: Tile | None = AnyMemTile,
        obj_type: type[np.ndarray] | None = None,
        depth: int | None = None,
        name: str | None = None,
        to_stream: TensorAccessPattern | None = None,
        from_stream: TensorAccessPattern | None = None,
        plio: bool = False,
        repeat_count: int | None = None,
        pad_value: int = 0,
        port: Port | None = None,
    ) -> ObjectFifo:
        """Forward an ObjectFifoHandle of type consumer to a newly-constructed ObjectFifo.

        This is a special case of the split() operation where the consumer handle
        is forwarded to the producer of a newly-constructed ObjectFifo.

        Args:
            tile (Tile, optional): The tile for the Forward operation. Also accepts None (treated as AnyMemTile). Defaults to AnyMemTile.
            obj_type (type[np.ndarray] | None, optional): The object type of the new ObjectFifo. Defaults to None.
            depth (int | None, optional): The depth of the new ObjectFifo. Defaults to None.
            name (str | None, optional): The name of the new ObjectFifo. If None is given, it
                is named after this one, or by the Program if this one is unnamed. Defaults to None.
            to_stream (TensorAccessPattern | None, optional): The new ObjectFifo's ``to_stream``;
                a padded one pads the forwarded stream. On a MemTile it may walk
                the whole stream of this fifo's objects, e.g. overlapping windows
                of rows: its tensor is the stream (a whole number of objects), the
                outer dimension enumerates the new fifo's objects and steps whole
                input objects, and the inner dimensions are one new object, at
                most one of them stepping by one input object. Padding only the
                outer dimension, by ``(before, after)``, adds that many zero
                objects ahead of and behind the stream; walk coordinates start at
                the first of them. The MemTile then holds the whole stream.
                Defaults to None.
            from_stream (TensorAccessPattern | None, optional): The new ObjectFifo's
                ``from_stream_per_cons``. Defaults to None.
            plio (bool, optional): Set plio on each new ObjectFifo. Defaults to False.
            repeat_count (int | None, optional): MemTile DMA repeat count for the new ObjectFifo (see ObjectFifo.repeat_count). Defaults to None.
            pad_value (int, optional): Per-element constant fill value for a padded
                ``to_stream`` (see ObjectFifo.pad_value). Defaults to 0.
            port (Port | None, optional): What drives the forwarded ObjectFifo's
                producer end, such as ``Port.dma(1)``. forward() builds that
                producer handle itself, so this is the only place to say it.
                Defaults to None (assigned by the compiler).

        Raises:
            ValueError: Arguments are Validated

        Returns:
            ObjectFifo: A newly constructed ObjectFifo whose producer used in this forward() operation.
        """
        if self._is_prod:
            raise ValueError(f"Cannot forward a {self.handle_type} ObjectFifoHandle")
        obj_types = [obj_type] if obj_type else None
        depths = [depth] if depth else None
        names = [name or self._derived_name("_fwd")]
        to_stream_arg = [to_stream] if to_stream is not None else None
        from_stream_arg = [from_stream] if from_stream is not None else None

        forward_fifo = self.split(
            [0],
            tile=tile,
            obj_types=obj_types,
            depths=depths,
            names=names,
            to_stream=to_stream_arg,
            from_stream=from_stream_arg,
            plio=plio,
            repeat_counts=[repeat_count] if repeat_count is not None else None,
            pad_value=[pad_value] if pad_value else None,
            ports=[port] if port is not None else None,
        )
        return forward_fifo[0]

    def resolve(
        self,
        loc: ir.Location | None = None,
        ip: ir.InsertionPoint | None = None,
    ) -> None:
        self._object_fifo.resolve(loc=loc, ip=ip)


class ObjectFifoLink(Declared, ObjectFifoEndpoint, PerDeviceConfigurationResolvable):
    """This is an object used internally by split(), join() and forward() operations."""

    def __init__(
        self,
        srcs: list[ObjectFifoHandle] | ObjectFifoHandle,
        dsts: list[ObjectFifoHandle] | ObjectFifoHandle,
        tile: Tile | None = AnyMemTile,
        src_offsets: list[int] | None = None,
        dst_offsets: list[int] | None = None,
        mode: ObjectFifoLinkMode = ObjectFifoLinkMode.Space,
    ):
        """Construct an ObjectFifoLink. This is either a many-to-one, one-to-many, or one-to-one operation.

        Args:
            srcs (list[ObjectFifoHandle] | ObjectFifoHandle): A list of consumer ObjectFifoHandles to link.
            dsts (list[ObjectFifoHandle] | ObjectFifoHandle): A list of producer ObjectFifoHandles to link.
            tile (Tile, optional): The tile where the link occurs. Also accepts None (treated as AnyMemTile). Defaults to AnyMemTile.
            src_offsets (list[int] | None, optional): If many sources, one offset per source
                is required to split the destination. Defaults to None (empty list).
            dst_offsets (list[int] | None, optional): If many destinations, one offset per
                destination is required to split the source. Defaults to None (empty list).
            mode (ObjectFifoLinkMode, optional): ``Space`` splits every object
                between the many side's fifos at the offsets; ``Time`` has them
                take turns with whole objects (merge() and dispatch()). Defaults
                to ``Space``.

        Raises:
            ValueError: Arguments are validated.
        """
        self._site = SourceSite.capture()
        self._mode = mode
        self._srcs = single_elem_or_list_to_list(srcs)
        self._dsts = single_elem_or_list_to_list(dsts)
        self._src_offsets = src_offsets if src_offsets is not None else []
        self._dst_offsets = dst_offsets if dst_offsets is not None else []
        self._resolving = False
        if (recording := active_recording()) is not None:
            recording.linked(self)

        if len(self._srcs) < 1:
            raise ValueError("An ObjectFifoLink must have at least one source")
        if len(self._dsts) < 1:
            raise ValueError("An ObjectFifoLink must have at least one destination")
        if len(self._srcs) != 1 and len(self._dsts) != 1:
            raise ValueError(
                "An ObjectFifoLink may only have > 1 of either sources or destinations, but not both"
            )
        if len(self._src_offsets) > 0 and len(self._src_offsets) != len(self._srcs):
            raise ValueError(
                "The number of source offsets does not match the number of sources"
            )
        if len(self._dst_offsets) > 0 and len(self._dst_offsets) != len(self._dsts):
            raise ValueError(
                "The number of destination offsets does not match the number of destinations"
            )
        if mode == ObjectFifoLinkMode.Time and (self._src_offsets or self._dst_offsets):
            raise ValueError("A time link moves whole objects and takes no offsets")
        self._op = None
        for s in self._srcs:
            s.endpoint = self
        for d in self._dsts:
            d.endpoint = self
        if tile is None:
            tile = AnyMemTile
        # Isolate singleton defaults, but retain user tiles shared with Workers
        # or other links so they resolve to the same logical tile.
        if any(
            tile is default for default in (AnyMemTile, AnyComputeTile, AnyShimTile)
        ):
            tile = tile.copy()
        # Respect explicit types and let the device infer fully placed tiles.
        placed = tile.col is not None and tile.row is not None
        if tile.tile_type is None and not placed:
            tile.tile_type = AIETileType.MemTile
        ObjectFifoEndpoint.__init__(self, tile)

    @property
    def srcs(self) -> tuple[ObjectFifoHandle, ...]:
        """The fifo ends it reads."""
        return tuple(self._srcs)

    @property
    def dsts(self) -> tuple[ObjectFifoHandle, ...]:
        """The fifo ends it fills."""
        return tuple(self._dsts)

    @property
    def src_offsets(self) -> tuple[int, ...]:
        """Where each source lands in a destination object, joining."""
        return tuple(self._src_offsets)

    @property
    def dst_offsets(self) -> tuple[int, ...]:
        """Where each destination's part starts in a source object, splitting."""
        return tuple(self._dst_offsets)

    @property
    def mode(self) -> ObjectFifoLinkMode:
        """``Space`` splits or joins every object; ``Time`` has the many side take turns."""
        return self._mode

    def _walked_objects(self) -> int | None:
        """Return how many input objects a 1:1 link's output walks, or None for a walk within one object.

        A `to_stream` that reaches past one input object walks the whole
        stream of them: its outer dimension enumerates the outputs and steps
        whole input objects, its inner dimensions are one output's transfer,
        and padding the outer dimension by `(before, after)` adds that many
        zero objects ahead of and behind the stream. The tensor it walks is
        the stream itself.

        Raises:
            ValueError: If the walk's tensor does not hold the objects it walks.
        """
        if len(self._srcs) != 1 or len(self._dsts) != 1:
            return None
        out = self._dsts[0]._object_fifo
        tap = out.to_stream
        if tap is None:
            return None
        in_size = math.prod(
            np_ndarray_type_get_shape(self._srcs[0]._object_fifo.consumer_obj_type)
        )
        dims = tap.transformation_dims
        reach = sum((size - 1) * stride for size, stride in dims)
        inner = math.prod(size for size, _ in dims[1:])
        if len(dims) < 2 or dims[0][0] < 2 or reach < in_size:
            return None
        if inner != math.prod(out.shape) or dims[0][1] % in_size:
            return None
        rows = [size for size, stride in dims[1:] if size > 1 and stride == in_size]
        before, after = (0, 0) if tap.padding is None else tap.padding[0]
        span = rows[0] if rows else 1
        objects = (dims[0][0] - 1) * (dims[0][1] // in_size) + span - before - after
        if sprod(tap.tensor_dims) != objects * in_size:
            raise ValueError(
                f"{out.display_name} to_stream {tap!r} walks a stream of {objects} "
                f"objects of {in_size} elements, but its tensor has shape "
                f"{tuple(tap.tensor_dims)}"
            )
        return objects

    def _transfer_sizes(self, of: ObjectFifo) -> list[int]:
        """Return the elements each transfer of `of`'s end of the link moves, per segment it walks.

        The link holds one shared object. A join or distribute splits it at its
        offsets and each participant moves its own segment, while the single
        fifo on the other side walks every segment; a 1:1 link moves the
        larger object, or the arriving one when the departing walk pads. The
        link's tile holds an input's objects as its consumer receives them
        (`consumer_obj_type`).
        """
        srcs = [h._object_fifo for h in self._srcs]
        dsts = [h._object_fifo for h in self._dsts]
        if self._mode == ObjectFifoLinkMode.Time:
            return [math.prod(of.shape)]
        in_size = math.prod(np_ndarray_type_get_shape(srcs[0].consumer_obj_type))
        if len(srcs) == len(dsts) == 1:
            out_size = math.prod(dsts[0].shape)
            objects = self._walked_objects()
            if objects is not None:
                return [objects * in_size if of is dsts[0] else in_size]
            padded = dsts[0].to_stream is not None and dsts[0].to_stream.padding
            return [out_size if out_size > in_size and not padded else in_size]
        shared, side, offsets = (
            (dsts[0], srcs, self._src_offsets)
            if len(srcs) > 1
            else (srcs[0], dsts, self._dst_offsets)
        )
        ends = [*offsets[1:], in_size if shared is srcs[0] else math.prod(shared.shape)]
        sizes = [end - start for start, end in zip(offsets, ends)]
        for i, participant in enumerate(side):
            if participant is of:
                return [sizes[i]]
        return sizes

    def __str__(self) -> str:
        srcs = [h._object_fifo.display_name for h in self._srcs]
        dsts = [h._object_fifo.display_name for h in self._dsts]
        return f"ObjectFifoLink({srcs} -> {dsts})"

    def resolve(
        self,
        loc: ir.Location | None = None,
        ip: ir.InsertionPoint | None = None,
    ) -> None:
        if not self._resolving:
            self._resolving = True

            # This function may be re-entrant as resolving sources/destinations
            # may call resolve on the object fifo endpoints, e.g., this function

            # We solve this be marking as _resolving BEFORE calling resolve on
            # sources or destinations.

            for s in self._srcs:
                s.resolve()
            for d in self._dsts:
                d.resolve()
            src_ops = [s.op for s in self._srcs]
            dst_ops = [d.op for d in self._dsts]
            self._op = object_fifo_link(
                src_ops,
                dst_ops,
                self._src_offsets,
                self._dst_offsets,
                mode=self._mode,
                loc=loc or self._site.location(),
                ip=ip,
            )
