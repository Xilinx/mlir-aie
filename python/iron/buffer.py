# buffer.py -*- Python -*-
#
# Copyright (C) 2024 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""Named memory region accessible by both Workers and the Runtime."""

from typing import TYPE_CHECKING, Sequence

import numpy as np

from .. import ir  # pyright: ignore[reportMissingImports, reportAttributeAccessIssue]
from ..dialects import memref  # pyright: ignore[reportAttributeAccessIssue]
from ..dialects.aie import buffer
from ..helpers.npdtypes import (
    NpuDType,
    np_ndarray_type_get_dtype,
    np_ndarray_type_get_shape,
    np_ndarray_type_of,
)
from ..helpers.sourceloc import Declared, SourceSite
from ..helpers.util import np_ndarray_type_to_memref_type
from .device import Tile
from .resolvable import NotResolvedError, PerDeviceConfigurationResolvable

if TYPE_CHECKING:
    from ..utils.compile.jit.markers import In, InOut, Out
    from .worker import Worker


class Resident:
    """Data one configuration leaves in a tile's memory for a later one to read.

    Every [`Buffer`][aie.iron.Buffer] and
    [`ObjectFifo`][aie.iron.ObjectFifo] given the same Resident keeps it at
    one tile and address in each configuration of a full ELF, and the other
    configurations keep their buffers off those bytes. The data survives the
    switch between configurations; locks do not, so a reader's configuration
    starts its own (an ObjectFifo given a Resident starts full).
    """

    def __init__(self, type: "type[np.ndarray]", name: str):
        """Name the data and its type.

        Args:
            type (type[np.ndarray]): The data's type, which every buffer
                resident for it has.
            name (str): The module-level symbol it lowers to, a
                ``memref.global``.
        """
        self._arr_type = np_ndarray_type_of(type)
        self._name = name

    @property
    def name(self) -> str:
        """The ``memref.global`` the buffers name as ``resident``."""
        return self._name

    @property
    def type(self) -> "type[np.ndarray]":
        """The data's type."""
        return self._arr_type

    def declare(self, ip: ir.InsertionPoint | None = None) -> ir.FlatSymbolRefAttr:
        """Declare the ``memref.global`` in the module ``ip`` is in, once, and name it.

        Args:
            ip: Where a buffer resident for it is being resolved; the current
                insertion point when None.

        Returns:
            The symbol a ``resident`` attribute names.

        Raises:
            ValueError: ``ip`` is in no module, or the module's symbol is
                already something else.
        """
        op = (ip or ir.InsertionPoint.current).block.owner.operation
        while op is not None and op.name != "builtin.module":
            op = op.parent
        if op is None:
            raise ValueError(f"Resident {self._name!r} is used outside a module.")
        table = ir.SymbolTable(op)
        if self._name in table:
            if not isinstance(table[self._name].opview, memref.GlobalOp):
                raise ValueError(
                    f"Resident {self._name!r} names a module symbol that is "
                    "not a memref.global."
                )
        else:
            memref.GlobalOp(
                self._name,
                ir.TypeAttr.get(np_ndarray_type_to_memref_type(self._arr_type)),
                sym_visibility="private",
                ip=ir.InsertionPoint.at_block_begin(op.regions[0].blocks[0]),
            )
        return ir.FlatSymbolRefAttr.get(self._name)


class Buffer(Declared, PerDeviceConfigurationResolvable):
    """A buffer that is available both to Workers and to the Runtime for operations.

    This is often used for Runtime Parameters.
    """

    def __init__(
        self,
        type: "type[np.ndarray] | In | Out | InOut | None" = None,
        initial_value: np.ndarray | None = None,
        name: str | None = None,
        tile: Tile | None = None,
        use_write_rtp: bool = False,
        address: int | None = None,
        mem_bank: int | None = None,
        resident: Resident | None = None,
    ):
        """Declare a memory region at the top-level of the design.

        The buffer is accessible by both Workers and the Runtime.

        Args:
            type (type[np.ndarray] | In | Out | InOut | None, optional): The type of the buffer,
                or a generator's tensor operand. Defaults to None.
            initial_value (np.ndarray | None, optional): An initial value to set the buffer
                to. Should be of same datatype and shape as the buffer. Defaults to None.
            name (str | None, optional): The name of the buffer. If none is given, the
                buffer is left unnamed, or its DeviceConfiguration names it if
                the runtime writes it. Defaults to None.
            tile (Tile | None, optional): The tile for the buffer. Automatically set to the
                Worker's tile when the buffer is passed in the Worker's fn_args list.
                Defaults to None.
            use_write_rtp (bool, optional): If use_write_rtp, write_rtp/read_rtp operations
                will be generated. Otherwise, traditional write/read operations will be
                used. Defaults to False.
            address (int | None, optional): Pin the buffer to a fixed L1 address. Needed
                for host-written RTP buffers the runtime pokes at a hardcoded address.
                Defaults to None (compiler-assigned).
            mem_bank (int | None, optional): Pin the buffer to a specific L1 memory bank.
                The pin is a hard constraint: if the bank cannot hold the buffer, the
                compiler reports an error rather than placing it elsewhere. Defaults to
                None (compiler-assigned).
            resident (Resident | None, optional): Keep the buffer's data for a
                later configuration: it takes the tile and address every buffer
                resident for the same data has, and other configurations keep
                off it. Its type must be the Resident's. Defaults to None.

        Raises:
            ValueError: If neither ``type`` nor ``initial_value`` is provided, or if
                ``address``/``mem_bank`` are provided but are not a non-negative int.
        """
        self._site = SourceSite.capture()
        if type is None and initial_value is None:
            raise ValueError("Must provide either type, initial value, or both.")
        if address is not None:
            if not isinstance(address, int) or isinstance(address, bool):
                raise ValueError(
                    f"Buffer address must be an int, but got "
                    f"{address.__class__.__name__}"
                )
            if address < 0:
                raise ValueError(f"Buffer address must be >= 0, but got {address}")
        if mem_bank is not None:
            if not isinstance(mem_bank, int) or isinstance(mem_bank, bool):
                raise ValueError(
                    f"Buffer mem_bank must be an int, but got "
                    f"{mem_bank.__class__.__name__}"
                )
            if mem_bank < 0:
                raise ValueError(f"Buffer mem_bank must be >= 0, but got {mem_bank}")
        if type is None:
            assert initial_value is not None
            type = np.ndarray[initial_value.shape, np.dtype[initial_value.dtype.type]]
        self._initial_value = initial_value
        self._name = name
        self._op = None
        self._arr_type = np_ndarray_type_of(type)
        self._use_write_rtp = use_write_rtp
        self._address = address
        self._mem_bank = mem_bank
        if resident is not None and resident.type != self._arr_type:
            raise ValueError(
                f"Buffer of type {self._arr_type} cannot be resident for "
                f"{resident.name!r}, whose type is {resident.type}."
            )
        self._resident = resident
        self._tile = tile
        # Whether the user pinned this Buffer to an explicit tile at
        # construction.  A Worker may auto-pin _tile later as a
        # convenience, so `_tile is not None` is not a reliable signal of
        # user intent; this flag is.  Only explicitly-placed Buffers may be
        # shared (read) across Workers — see Worker.
        self._explicit_tile = tile is not None
        self._owner_worker: "Worker | None" = None

    @property
    def tile(self) -> Tile | None:
        """The tile this buffer is on."""
        return self._tile

    @property
    def name(self) -> str | None:
        """The buffer's symbol, which another op refers to it by."""
        return self._name

    def place(self, tile: Tile) -> Tile:
        """Put this buffer on ``tile`` unless it already has one.

        Args:
            tile: The tile to place an unplaced buffer on.

        Returns:
            The tile the buffer is on, which differs from ``tile`` if it was
            already placed elsewhere.
        """
        if self._tile is None:
            self._tile = tile
        return self._tile

    def tiles(self) -> list:
        """Tile dependency for DeviceConfiguration tile discovery.

        Pinned Buffers (e.g. a compute [`Worker`][aie.iron.Worker] reading a
        neighbor tile's L1 directly) need their tile registered with the
        Device before `resolve` runs. Worker-attached Buffers without an
        explicit placement get pinned to the Worker's tile in
        [`Worker`][aie.iron.Worker]'s constructor, which is already discoverable
        via `Worker.tile`; this method exposes any extra cross-tile
        placements.
        """
        return [self._tile] if self._tile is not None else []

    @property
    def shape(self) -> Sequence[int]:
        """The shape of the buffer."""
        return np_ndarray_type_get_shape(self._arr_type)

    @property
    def dtype(self) -> type[NpuDType]:
        """The per-element datatype of the buffer."""
        return np_ndarray_type_get_dtype(self._arr_type)

    @property
    def op(self):
        if self._op is None:
            raise NotResolvedError()
        return self._op

    def __getitem__(self, idx):
        if self._op is None:
            raise AttributeError(
                "Cannot index into Buffer before it has been resolved."
            )
        return self._op[idx]

    def __setitem__(self, idx, source):
        if self._op is None:
            raise AttributeError(
                "Cannot index into Buffer before it has been resolved."
            )
        else:
            self._op[idx] = source

    def resolve(
        self,
        loc: ir.Location | None = None,
        ip: ir.InsertionPoint | None = None,
    ) -> None:
        if not self._op:
            if not self._tile:
                raise ValueError("Cannot resolve buffer until it has been placed.")
            self._op = buffer(
                tile=self._tile.op,
                datatype=self._arr_type,
                name=self._name,
                address=self._address,
                mem_bank=self._mem_bank,
                initial_value=self._initial_value,
                use_write_rtp=self._use_write_rtp,
                resident=(
                    self._resident.declare(ip) if self._resident is not None else None
                ),
                loc=loc or self._site.location(self._name),
                ip=ip,
            )
