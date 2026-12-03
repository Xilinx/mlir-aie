# operator.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The declaration half of an operator: construction, copies and identity.

A library's operator class (IRON's) subclasses ``Operator`` with
``library=True`` and adds building, tuning and dispatch; each class below it
is read into a ``Declaration`` as its body finishes.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import MISSING
from enum import Enum
from types import FunctionType, MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

if sys.version_info >= (3, 11):
    from typing import Self, dataclass_transform
else:
    from typing_extensions import Self, dataclass_transform

import numpy as np
from aie.helpers.npdtypes import is_block_float

from ...hostruntime import set_current_device
from .declaration import Declaration

if TYPE_CHECKING:
    # aie.iron imports this module.
    from aie.iron.device import Device


def _key_value(value: Any) -> Any:
    """Return `value` as a key holds it, one spelling per value.

    An Enum is its value, so renaming a member moves no key; a NumPy scalar
    type is its dtype and a NumPy integer its int, so ``np.float32`` and
    ``np.dtype(np.float32)``, or ``np.int64(64)`` and ``64``, share a key. A
    block-float type, which NumPy has no dtype for, is its class. A tuple or
    list is the tuple of its items' keys. A bool and a float are tagged,
    since ``True == 1`` and ``-0.0 == 0.0`` while their designs differ.
    """
    if isinstance(value, Enum):
        return _key_value(value.value)
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (float, np.floating)):
        return ("float", float(value).hex())
    if isinstance(value, (tuple, list)):
        return tuple(_key_value(v) for v in value)
    if (
        isinstance(value, type)
        and issubclass(value, np.generic)
        and not is_block_float(value)
    ):
        return np.dtype(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


class Unresolvable(ValueError):
    """No legal resolution exists for this operator on this device."""


@dataclass_transform(kw_only_default=True, eq_default=False)
class Operator:
    """An operator. Subclass it; each subclass's body is its declaration.

    Attributes:
        declaration: What the class declares.
        reference_only: The operator has a reference and no kernel yet.
        trace: What the build traces, or None.
    """

    declaration: ClassVar[Declaration]
    reference_only: ClassVar[bool] = False
    _library: ClassVar[type] = None  # pyright: ignore[reportAssignmentType]
    trace: Any = None

    def __init_subclass__(cls, library: bool = False, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if library:
            cls._library = cls
            return
        library_cls = cls._library or Operator
        cls.declaration = Declaration._of_class(cls, library_cls)
        if cls.reference_only:
            kernel = [
                n
                for k in cls.__mro__
                if k is not library_cls and issubclass(k, library_cls)
                for n in ("build", "kernel", "sequence", "exported_design")
                if n in vars(k)
            ]
            if kernel:
                raise TypeError(
                    f"{cls.__name__} is reference_only, so it declares no {kernel[0]}()"
                )

    def __init__(self, *, trace: Any = None, **given: Any) -> None:
        params = self.declaration.params
        unknown = [n for n in given if n not in params or not params[n].init]
        if unknown:
            raise TypeError(f"{type(self).__name__}() takes no argument {unknown}")
        missing = [
            n
            for n, p in params.items()
            if p.init and p.default is MISSING and p.derive is None and n not in given
        ]
        if missing:
            raise TypeError(f"{type(self).__name__}() needs {missing}")
        self.trace = trace
        self._given = frozenset(n for n, v in given.items() if v is not None)
        self._set(given)

    def _set(self, given: dict[str, Any]) -> None:
        """Set every parameter: given, else its default or what computes it.

        None counts as not given. Plain defaults are set first; then each
        function default or ``derive`` is computed in declaration order. A
        given ``derive`` parameter must equal what it computes.

        Raises:
            TypeError: An ``Enum``-domain tunable holds another type, or a
                value no key can hash.
            ValueError: A computed parameter is None, or a given ``derive``
                one disagrees.
        """
        params = self.declaration.params
        computed = {
            n
            for n, p in params.items()
            if p.derive is not None or isinstance(p.default, FunctionType)
        }
        for n, p in params.items():
            value = given.get(n)
            plain = n not in computed and p.default is not MISSING
            vars(self)[n] = p.default if value is None and plain else value
        self._resolved = False
        self._resolved_for: Any = None
        self._unresolved: Self = self
        for n, p in params.items():
            if n in computed and vars(self)[n] is None:
                value = (p.derive or p.default)(self)
                if value is None and n not in self.declaration.nullable:
                    raise ValueError(
                        f"{type(self).__name__}: {n} (None) must be given: nothing computes it"
                    )
                vars(self)[n] = value
            domain = p.domain
            value = vars(self)[n]
            if (
                isinstance(domain, type)
                and issubclass(domain, Enum)
                and value is not None
                and not isinstance(value, domain)
            ):
                raise TypeError(
                    f"{type(self).__name__}: {n} ({value!r}) must be a {domain.__name__}"
                )
        for n in params:
            try:
                hash(_key_value(vars(self)[n]))
            except TypeError:
                raise TypeError(
                    f"{type(self).__name__}: {n} ({vars(self)[n]!r}) is unhashable, so no key can hold it"
                ) from None
        for n in computed:
            p = params[n]
            if (
                p.derive is not None
                and given.get(n) is not None
                and given[n] != (expected := p.derive(self))
            ):
                raise ValueError(
                    f"{type(self).__name__}: {n} ({given[n]!r}) must be {expected!r}, what its other parameters make it"
                )
        self.validate()
        self._bind()

    def _bind(self) -> None:
        self._bound = {
            m.name: m.of(self)
            for m in self.declaration.members
            if m.when is None or m.when.holds(vars(self)[m.when.reads.name])
        }

    @property
    def bound(self) -> Mapping[str, Any]:
        """What each present member reads as on this operator."""
        return MappingProxyType(self._bound)

    def validate(self) -> None:
        """Check the parameters on their own; raise ``ValueError``. Runs at construction."""

    def compatible(self) -> None:
        """Check the parameters against the resolved tunables; raise ``Unresolvable``.

        Runs on the copy ``resolved`` returns.
        """

    def resolve(self, dev: Device) -> Self:
        """Return a copy with every tunable filled for ``dev``.

        Args:
            dev: The device the tunables are chosen for.

        Returns:
            The resolved copy.

        Raises:
            Unresolvable: No legal value exists on ``dev``.
        """
        return self.replace()

    def resolved(self, dev: Device) -> Self:
        """Return this operator resolved for ``dev``, which is current while it resolves and is checked.

        One already resolved for ``dev`` is itself. One that came from an
        unresolved operator, by resolving or by ``replace`` of a resolved one,
        is resolved for ``dev`` from that operator.

        Raises:
            TypeError: ``resolve`` returned ``self`` or another class.
            Unresolvable: ``resolve`` left a tunable that is not optional
                None.
        """
        if self._resolved and self._resolved_for == dev:
            return self
        if self._unresolved is not self:
            return self._unresolved.resolved(dev)
        with set_current_device(dev):
            new = self.resolve(dev)
            if new is self or not isinstance(new, type(self)):
                raise TypeError(
                    f"{type(self).__name__}.resolve() must return a copy, self.replace(...)"
                )
            missing = [
                n
                for n, p in self.declaration.params.items()
                if p.tunable and not p.optional and vars(new)[n] is None
            ]
            if missing:
                raise Unresolvable(
                    f"{type(self).__name__}.resolve() left {missing} unset for {dev}"
                )
            new.compatible()
        new._resolved = True
        new._resolved_for = dev
        new._unresolved = self
        return new

    def replace(self, **changes: Any) -> Self:
        """Return a copy with ``changes``, which may name any parameter.

        A parameter not in ``changes`` that a ``derive`` or a function default
        computed is computed again; one a caller gave, a ``derive`` one
        included, keeps its value (give it None to compute it again). The
        copy is not resolved, but its keys keep naming the device its
        tunables were resolved for, and a copy of a resolved operator
        resolves for another device from the unresolved one, with
        ``changes`` applied, as the original does.
        """
        params = self.declaration.params
        unknown = [n for n in changes if n not in params]
        if unknown:
            raise TypeError(f"{type(self).__name__} has no parameter {unknown}")
        kept = {
            n: vars(self)[n]
            for n, p in params.items()
            if n in self._given
            or (p.derive is None and not isinstance(p.default, FunctionType))
        }
        new = object.__new__(type(self))
        new.trace = self.trace
        new._given = self._given.difference(changes) | {
            n for n, v in changes.items() if v is not None
        }
        new._set(kept | changes)
        new._resolved_for = self._resolved_for
        if self._unresolved is not self:
            unresolved = self._unresolved
            new._unresolved = unresolved.replace(**changes) if changes else unresolved
        return new

    def copy(self) -> Self:
        """Return a fresh instance with every value, still resolved as this one is."""
        new = self.replace()
        new._resolved = self._resolved
        return new

    def layout(self) -> Self:
        """Return this operator as its cores see it: the key's parameters and the members."""
        view = object.__new__(type(self))
        vars(view).update(
            {n: vars(self)[n] for n in self.declaration.key}, trace=self.trace
        )
        # Bound to the view, a member's dims read through it, so a parameter
        # outside the key raises there too.
        view._bound = {
            m.name: m.of(view)
            for m in self.declaration.members
            if m.name in self._bound
        }
        return view

    def array_key(self) -> tuple:
        """Return the identity two operators share their cores by.

        It names the device this operator is resolved for (None until
        resolved), since the resolved tunables depend on it.
        """
        dev = self._resolved_for
        params = self.declaration.params
        key = (
            type(self),
            ("device", None if dev is None else dev.name),
            *(
                (n, _key_value(vars(self)[n]))
                for n in self.declaration.key
                if not (params[n].optional and vars(self)[n] is None)
            ),
        )
        return key if self.trace is None else (*key, ("trace", self.trace))

    def design_key(self) -> tuple:
        """Return the identity two operators share a build by: the device and every parameter."""
        dev = self._resolved_for
        return (
            type(self),
            (
                ("device", None if dev is None else dev.name),
                ("trace", self.trace),
                *(
                    (n, _key_value(vars(self)[n]))
                    for n, p in self.declaration.params.items()
                    if not (p.optional and vars(self)[n] is None)
                ),
            ),
        )

    def __repr__(self) -> str:
        own = ", ".join(
            f"{n}={vars(self)[n]!r}"
            for n, p in self.declaration.params.items()
            if p.repr and not (p.optional and vars(self)[n] is None)
        )
        return f"{type(self).__name__}({own})"
