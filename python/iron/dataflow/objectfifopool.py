# objectfifopool.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""A pool of buffers and locks that a core reaches through acquire and release.

An [`ObjectFifo`][aie.iron.ObjectFifo] states both ends of a transfer and generates
the buffers, the locks and the DMA programs at each end. A
[`ObjectFifoPool`][aie.iron.ObjectFifoPool] states one end only. The other end belongs to a
DMA program the author writes, so a design keeps an ordered multi-BD
[`TileDma`][aie.iron.TileDma] and still lets its core read like any other fifo
consumer.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ... import ir  # pyright: ignore[reportMissingImports, reportAttributeAccessIssue]
from ...dialects._aie_enum_gen import (  # pyright: ignore[reportMissingImports]
    ObjectFifoRole,
)
from ...dialects._aie_ops_gen import (  # pyright: ignore[reportMissingImports]
    objectfifo_acquire,
    objectfifo_core_endpoint,
    objectfifo_dma_endpoint,
    objectfifo_pool,
    objectfifo_release,
    objectfifo_segment,
)
from ...dialects.aie import (
    object_fifo_core_endpoint_access_type,  # pyright: ignore[reportAttributeAccessIssue]
)
from ...helpers.npdtypes import np_ndarray_type_get_shape
from ...helpers.sourceloc import Declared, SourceSite
from ...helpers.util import np_ndarray_type_to_memref_type
from ..device import Tile
from ..resolvable import NotResolvedError, PerDeviceConfigurationResolvable
from .endpoint import ObjectFifoEndpoint


def _named(thing, what: str) -> str:
    """Return ``thing``'s symbol name, which a pool refers to by name."""
    name = getattr(thing, "name", None)
    if not name:
        raise ValueError(
            f"ObjectFifoPool names its {what} in the IR, so {thing!r} needs a "
            "name. A DeviceConfiguration names one it reaches through a Worker; "
            "otherwise pass name= when you construct it"
        )
    return name


class PoolSegment:
    """One slice of an [`ObjectFifoPool`][aie.iron.ObjectFifoPool]'s object, and its locks.

    Segments partition the object in increasing offset order and together
    cover it exactly. Each carries a produce and a consume lock, so several
    actors can hold disjoint slices at once. A pool several readers drain
    whole, each at its own pace, leads instead with one whole-object segment
    per reader, which its filler fills all of.

    ``manual_fill`` and ``manual_drain`` hand one end to a DMA program the
    author writes. That end names no handle, and the author owes it the lock
    protocol the other end expects: a filler acquires ``produce_lock`` and
    releases ``consume_lock`` once per object, a drainer the reverse.
    """

    def __init__(
        self,
        size: int,
        *,
        offset: int = 0,
        name: str | None = None,
        produce_lock=None,
        consume_lock=None,
        manual_fill: bool = False,
        manual_drain: bool = False,
    ):
        """Construct a PoolSegment.

        Args:
            size (int): Elements of the object this segment spans.
            offset (int, optional): Its first element. Defaults to 0.
            name (str | None, optional): Its symbol. The pool names it when
                this is None. Defaults to None.
            produce_lock (Lock | None, optional): The lock a filler takes. The
                compiler makes one when this is None, which a hand-written DMA
                program cannot then name. Defaults to None.
            consume_lock (Lock | None, optional): The lock a drainer takes,
                under the same rule. Defaults to None.
            manual_fill (bool, optional): A DMA program the author writes fills
                this segment. Defaults to False.
            manual_drain (bool, optional): The same at the draining end.
                Defaults to False.
        """
        self.size = size
        self.offset = offset
        self.name = name
        self.produce_lock = produce_lock
        self.consume_lock = consume_lock
        self.manual_fill = manual_fill
        self.manual_drain = manual_drain

    def _resolve(self, index: int, base: str) -> None:
        """Emit this segment, inside its pool's body."""
        locks = {}
        if self.produce_lock is not None:
            locks["produce_lock"] = _named(self.produce_lock, "produce lock")
        if self.consume_lock is not None:
            locks["consume_lock"] = _named(self.consume_lock, "consume lock")
        objectfifo_segment(
            self.name or f"{base}_s{index}",
            self.offset,
            self.size,
            manual_fill=self.manual_fill or None,
            manual_drain=self.manual_drain or None,
            **locks,
        )

    def __repr__(self) -> str:
        return (
            f"PoolSegment(size={self.size}, offset={self.offset}, "
            f"name={self.name!r})"
        )


class ObjectFifoPool(Declared, PerDeviceConfigurationResolvable):
    """A rotating set of buffers on one tile, and the locks that guard them.

    Example:
        ```python
        prod, cons = Lock(tile=t, init=1), Lock(tile=t, init=0)
        pool = ObjectFifoPool(
            np.ndarray[(256,), np.dtype[np.int32]],
            tile=t,
            buffers=[Buffer(type=ty, tile=t)],
            segments=[PoolSegment(256, produce_lock=prod, consume_lock=cons, manual_fill=True)],
        )
        # The Worker takes pool.cons() and calls acquire(1) / release(1) on it.
        # A hand-written Bd acquires `prod` and releases `cons`.
        ```
    """

    def __init__(
        self,
        obj_type: type[np.ndarray],
        *,
        tile: Tile,
        depth: int = 1,
        name: str | None = None,
        buffers: Sequence | None = None,
        segments: Sequence[PoolSegment] | None = None,
        produce_lock=None,
        consume_lock=None,
        manual_fill: bool = False,
        manual_drain: bool = False,
    ):
        """Construct an ObjectFifoPool.

        Args:
            obj_type (type[np.ndarray]): The type of one object.
            tile (Tile): The tile holding the buffers and the locks.
            depth (int, optional): Objects in the rotation. Defaults to 1.
            name (str | None, optional): The pool's symbol. Defaults to None.
            buffers (Sequence[Buffer] | None, optional): ``depth`` buffers to
                use. The compiler makes them when this is None. Defaults to
                None.
            segments (Sequence[PoolSegment] | None, optional): How the object
                divides: whole-object segments, one per reader, then pieces
                tiling it. Defaults to one segment spanning it.
            produce_lock (Lock | None, optional): The lone segment's produce
                lock. Ignored when ``segments`` is given. Defaults to None.
            consume_lock (Lock | None, optional): Its consume lock, under the
                same rule. Defaults to None.
            manual_fill (bool, optional): Set ``manual_fill`` on that lone
                segment. Ignored when ``segments`` is given. Defaults to False.
            manual_drain (bool, optional): The same at the draining end.
                Defaults to False.

        Raises:
            ValueError: Arguments are validated.
        """
        if depth < 1:
            raise ValueError(f"ObjectFifoPool depth must be > 0, but got {depth}")
        if buffers is not None and len(buffers) != depth:
            raise ValueError(
                f"ObjectFifoPool of depth {depth} takes {depth} buffers, "
                f"got {len(buffers)}"
            )
        self._site = SourceSite.capture()
        self._obj_type = obj_type
        self._tile = tile
        self._depth = depth
        self.name = name
        self._buffers = list(buffers) if buffers is not None else None
        if segments is None:
            elems = math.prod(np_ndarray_type_get_shape(obj_type))
            segments = [
                PoolSegment(
                    elems,
                    produce_lock=produce_lock,
                    consume_lock=consume_lock,
                    manual_fill=manual_fill,
                    manual_drain=manual_drain,
                )
            ]
        self._segments = list(segments)
        self._check_segments()
        self._op = None
        self._handles: list[ObjectFifoPoolHandle] = []

    def _check_segments(self) -> None:
        """Check the segments as `aie.objectfifo.pool` does.

        Leading whole-object segments are readers', one each; the segments
        after them cover the object in increasing offset order.

        Raises:
            ValueError: If the segments after the readers' leave a gap,
                overlap or fall short of the object.
        """
        elems = math.prod(np_ndarray_type_get_shape(self._obj_type))
        readers = 0
        while (
            readers + 1 < len(self._segments)
            and self._segments[readers].offset == 0
            and self._segments[readers].size == elems
        ):
            readers += 1
        at = 0
        for segment in self._segments[readers:]:
            if segment.offset != at:
                raise ValueError(
                    f"ObjectFifoPool segment at offset {segment.offset} leaves a "
                    f"gap or overlaps the one before it, which ends at {at}"
                )
            at += segment.size
        if at != elems:
            raise ValueError(
                f"ObjectFifoPool segments cover {at} of the object's {elems} elements"
            )

    @property
    def obj_type(self) -> type[np.ndarray]:
        """The type of one object."""
        return self._obj_type

    @property
    def tile(self) -> Tile:
        """The tile holding the buffers and the locks."""
        return self._tile

    @property
    def buffers(self) -> list | None:
        """The buffers given at construction, which a hand-written BD names."""
        return list(self._buffers) if self._buffers is not None else None

    @property
    def segments(self) -> list[PoolSegment]:
        """The segments, in increasing offset order."""
        return list(self._segments)

    @property
    def handles(self) -> list["ObjectFifoPoolHandle"]:
        """The handles taken on this pool."""
        return list(self._handles)

    def resources(self) -> list:
        """Return the buffers and locks this pool refers to by symbol."""
        locks = [
            lock
            for segment in self._segments
            for lock in (segment.produce_lock, segment.consume_lock)
            if lock is not None
        ]
        return [*(self._buffers or []), *locks]

    def name_symbols(self, claim) -> None:
        """Name every symbol this pool refers to that the design left unnamed.

        Args:
            claim: Takes a preferred name and returns one free of collisions.
        """
        assert self.name is not None, "a pool is named before its symbols"
        for index, buffer in enumerate(self._buffers or []):
            if buffer.name is None:
                buffer._name = claim(f"{self.name}__buf{index}")
        for index, segment in enumerate(self._segments):
            for lock, role in (
                (segment.produce_lock, "prod"),
                (segment.consume_lock, "cons"),
            ):
                if lock is not None and lock.name is None:
                    lock._name = claim(f"{self.name}__{role}lock{index}")
        for handle in self._handles:
            if handle.name is None:
                handle._name = claim(handle.symbol_on(self.name))

    @property
    def op(self):
        if self._op is None:
            raise NotResolvedError()
        return self._op

    def tiles(self) -> list[Tile]:
        return [self._tile]

    def _segment_names(self, segments: Sequence[PoolSegment] | None) -> list[str]:
        """Return the symbols of ``segments``, or every one of the pool's."""
        chosen = self._segments if segments is None else list(segments)
        for segment in chosen:
            if segment not in self._segments:
                raise ValueError(f"{segment!r} is not a segment of this pool")
        base = self.name or "pool"
        return [
            segment.name or f"{base}_s{self._segments.index(segment)}"
            for segment in chosen
        ]

    def cons(
        self, segments: Sequence[PoolSegment] | None = None, name: str | None = None
    ) -> "ObjectFifoPoolHandle":
        """Return a handle a Worker drains the pool through."""
        return self._handle(ObjectFifoRole.Drain, segments, name)

    def prod(
        self, segments: Sequence[PoolSegment] | None = None, name: str | None = None
    ) -> "ObjectFifoPoolHandle":
        """Return a handle a Worker fills the pool through."""
        return self._handle(ObjectFifoRole.Fill, segments, name)

    def _handle(self, role, segments, name) -> "ObjectFifoPoolHandle":
        handle = ObjectFifoPoolHandle(self, role, segments, name)
        self._handles.append(handle)
        return handle

    def dma(
        self,
        role: ObjectFifoRole,
        name: str,
        segments: Sequence[PoolSegment] | None = None,
        *,
        channel: int | None = None,
        out_of_order: bool = False,
    ) -> "ObjectFifoPoolDma":
        """Return a DMA channel of the pool's tile that fills or drains it.

        Args:
            role: Whether the channel fills the pool or drains it.
            name: The endpoint's symbol, which a route names.
            segments: The segments it moves. Defaults to every one of the
                pool's.
            channel: The DMA channel, pinned. Allocation picks one when this
                is None.
            out_of_order: Packet headers select the receiving descriptors
                (filling), or name them (draining).

        Returns:
            The endpoint, emitted when it is resolved.
        """
        return ObjectFifoPoolDma(self, role, name, segments, channel, out_of_order)

    def resolve(
        self,
        loc: ir.Location | None = None,
        ip: ir.InsertionPoint | None = None,
    ) -> None:
        if self._op is not None:
            return
        if self._tile is None:
            raise ValueError("Cannot resolve ObjectFifoPool until it has been placed.")
        base = self.name or "pool"
        buffers = (
            [_named(buffer, "buffer") for buffer in self._buffers]
            if self._buffers is not None
            else None
        )
        self._op = objectfifo_pool(
            base,
            self._tile.op,
            self._depth,
            ir.TypeAttr.get(np_ndarray_type_to_memref_type(self._obj_type)),
            buffers=buffers,
            loc=loc or self._site.location(base),
            ip=ip,
        )
        block = self._op.regions[0].blocks.append()
        with ir.InsertionPoint(block):
            for index, segment in enumerate(self._segments):
                segment._resolve(index, base)

    @property
    def display_name(self) -> str:
        """The name, or before one is assigned, how an error names it."""
        return self.name or self._site.describe(type(self).__name__)

    def __str__(self) -> str:
        return (
            f"ObjectFifoPool({self._obj_type}, tile={self._tile}, "
            f"depth={self._depth}, name={self.display_name!r}, "
            f"segments={len(self._segments)})"
        )


class ObjectFifoPoolDma:
    """A DMA channel of an [`ObjectFifoPool`][aie.iron.ObjectFifoPool]'s tile filling or draining it.

    Obtain one from
    [`ObjectFifoPool.dma()`][aie.iron.dataflow.objectfifopool.ObjectFifoPool.dma]
    and name it in an `aie.route` to or from another endpoint.
    """

    def __init__(
        self,
        pool: ObjectFifoPool,
        role: ObjectFifoRole,
        name: str,
        segments: Sequence[PoolSegment] | None,
        channel: int | None,
        out_of_order: bool,
    ):
        self._pool = pool
        self._role = role
        self._segments = segments
        self._channel = channel
        self._out_of_order = out_of_order
        self.name = name
        self._op = None

    @property
    def op(self):
        if self._op is None:
            raise NotResolvedError()
        return self._op

    def resolve(
        self,
        loc: ir.Location | None = None,
        ip: ir.InsertionPoint | None = None,
    ) -> None:
        if self._op is not None:
            return
        self._pool.resolve(loc=loc, ip=ip)
        self._op = objectfifo_dma_endpoint(
            self.name,
            self._pool.tile.op,
            self._role,
            self._pool.name or "pool",
            segments=self._pool._segment_names(self._segments),
            channel_index=self._channel,
            out_of_order=self._out_of_order or None,
            loc=loc,
            ip=ip,
        )

    def __str__(self) -> str:
        return f"ObjectFifoPoolDma({self._pool}, role={self._role}, name={self.name!r})"


class ObjectFifoPoolHandle(Declared, PerDeviceConfigurationResolvable):
    """What a Worker acquires and releases an [`ObjectFifoPool`][aie.iron.ObjectFifoPool]'s objects through.

    Obtain one from
    [`ObjectFifoPool.cons()`][aie.iron.dataflow.objectfifopool.ObjectFifoPool.cons]
    or
    [`ObjectFifoPool.prod()`][aie.iron.dataflow.objectfifopool.ObjectFifoPool.prod]
    and pass it to a [`Worker`][aie.iron.Worker] as a function argument, as for an
    [`ObjectFifoHandle`][aie.iron.dataflow.objectfifo.ObjectFifoHandle]. A core
    body takes either and cannot tell them apart.
    """

    def __init__(self, pool: ObjectFifoPool, role, segments, name: str | None):
        self._site = SourceSite.capture()
        self._pool = pool
        self._role = role
        self._segments = segments
        self._name = name
        self._op = None
        self._endpoint = None

    @property
    def name(self) -> str | None:
        """The endpoint's symbol."""
        return self._name

    @property
    def verb(self) -> str:
        """What this handle does to the pool, as its symbol spells it."""
        return "cons" if self._role == ObjectFifoRole.Drain else "prod"

    def symbol_on(self, pool_name: str) -> str:
        """Return the symbol this handle takes when it has no name.

        Args:
            pool_name: The pool's symbol.

        Returns:
            `<pool>__<verb>`, numbered from the second handle that shares
            its verb on the pool: `act__cons`, `act__cons1`, ...
        """
        peers = [h for h in self._pool.handles if h.verb == self.verb]
        index = peers.index(self)
        return f"{pool_name}__{self.verb}{index or ''}"

    @property
    def pool(self) -> ObjectFifoPool:
        """The pool this handle reaches."""
        return self._pool

    @property
    def endpoint(self) -> ObjectFifoEndpoint | None:
        """The endpoint of this ObjectFifoPoolHandle."""
        return self._endpoint

    @endpoint.setter
    def endpoint(self, endpoint: ObjectFifoEndpoint) -> None:
        if self._endpoint and self._endpoint != endpoint:
            raise ValueError(
                f"Endpoint already set for ObjectFifoPoolHandle "
                f"{self._name or self._pool.display_name}: "
                f"Set to {self._endpoint}, trying to set to {endpoint}"
            )
        self._endpoint = endpoint

    @property
    def op(self):
        if self._op is None:
            raise NotResolvedError()
        return self._op

    def tiles(self) -> list[Tile]:
        return self._pool.tiles()

    def acquire(self, num_elem: int = 1):
        """Acquire ``num_elem`` objects, as an ObjectFifo handle does.

        Returns the object itself for one, and the list for more. The buffers
        a hand-written DMA program fills reach the core this way.
        """
        if num_elem < 1:
            raise ValueError("Must acquire at least one object")
        types = [object_fifo_core_endpoint_access_type(self.op.operation)] * num_elem
        result = objectfifo_acquire(types, self.op.sym_name.value)
        if num_elem == 1:
            return result
        return list(result)

    def release(self, num_elem: int = 1, *, assume_queue_space: bool = False) -> None:
        """Release ``num_elem`` objects back to the other end.

        ``assume_queue_space=True`` asserts room for every DMA push generated
        by this release, omitting its queue-space polling. The programmer must
        guarantee room on every execution; a full queue can discard a task and
        prevent progress. Buffer synchronization and the pushes remain.
        """
        if num_elem < 1:
            raise ValueError("Must release at least one object")
        objectfifo_release(
            self.op.sym_name.value, num_elem, assume_queue_space=assume_queue_space
        )

    def resolve(
        self,
        loc: ir.Location | None = None,
        ip: ir.InsertionPoint | None = None,
    ) -> None:
        if self._op is not None:
            return
        self._pool.resolve(loc=loc, ip=ip)
        base = self._pool.name or "pool"
        if self._name is None:
            # A DeviceConfiguration names handles before this; only a pool
            # resolved outside one lands here.
            self._name = self.symbol_on(base)
        segments = self._pool._segment_names(self._segments)
        # The core that took this handle is the one that reaches the objects,
        # so the endpoint sits on its tile; the verifier rejects an endpoint
        # reached from anywhere else. An unplaced endpoint falls back to the
        # pool's own tile.
        tile = self._endpoint.tile if self._endpoint is not None else None
        tile = tile or self._pool.tile
        self._op = objectfifo_core_endpoint(
            self._name,
            tile.op,
            self._role,
            base,
            segments=segments,
            loc=loc or self._site.location(self._name),
            ip=ip,
        )

    def __str__(self) -> str:
        return (
            f"ObjectFifoPoolHandle({self._pool}, role={self._role}, "
            f"name={self._name!r})"
        )
