# declaration.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""What an operator class declares, read once as its body finishes.

The record only reads the class: each ``param()``, ``tunable()``,
``per_call()`` and ``In``/``Out``/``InOut`` stays the attribute it was written
as.
"""

from __future__ import annotations

import functools
import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import MISSING
from enum import Enum
from types import FunctionType, SimpleNamespace
from typing import Any, ClassVar, get_args, get_origin

import numpy as np

from .markers import _Operand
from .params import Flag, Match, Member, OperatorParam, PerCallMember, Select, _text


def _foreign(d, owner: type) -> bool:
    """Return whether ``d`` is neither an integer nor a parameter of ``owner``."""
    if isinstance(d, OperatorParam):
        return d.owner is None or not issubclass(owner, d.owner)
    return isinstance(d, bool) or not isinstance(d, (int, np.integer))


def _names(dims) -> set[str]:
    """Return the parameters ``dims`` name, through ``Select``."""
    out: set[str] = set()
    for d in dims:
        if isinstance(d, OperatorParam):
            out.add(d.name)
        elif isinstance(d, Select):
            if isinstance(d.flag, Flag):
                out.add(d.flag.reads.name)
            out |= _names((*(d.when_true or ()), *(d.when_false or ())))
    return out


def _leaves(dims):
    """Yield the dimensions ``dims`` may resolve to, through nested ``Select``."""
    for d in dims:
        if isinstance(d, Select):
            yield from _leaves((d.when_true or ()) + (d.when_false or ()))
        else:
            yield d


def _selects(dims):
    """Yield every selection in ``dims``, including nested branches."""
    for d in dims:
        if isinstance(d, Select):
            yield d
            yield from _selects((d.when_true or ()) + (d.when_false or ()))


class Declaration:
    """What an operator declares, read from a class body or a generator's signature.

    Attributes:
        name: The class's or the generator's name.
        params: Every compile-time parameter (``param()``, ``tunable()``,
            ``CompileTime[T]``), by name, a base's first.
        members: The operands and per-call values, the most derived body's
            order first.
        nullable: The parameters annotated ``T | None``: a shape dimension
            of one is present only where it is not None.
        scalars: A generator's parameters with no marker.
        signature: A generator's signature, its annotations evaluated, which
            binds a call's arguments.
        tunables: The tunables a caller or the tuner sets (``init=True``).
        key: The parameters the cores are built from: every tunable, what a
            stream's ``obj_shape=``, ``per=``, ``dtype=``, ``when=``,
            ``coded=`` or ``capacity=`` names, a stream's row length where it
            may be coded, and every ``param(array=True)``.
    """

    def __init__(
        self,
        name: str,
        params: dict[str, OperatorParam],
        members: tuple[Member, ...],
        nullable: frozenset[str] = frozenset(),
        scalars: tuple[str, ...] = (),
        signature: inspect.Signature | None = None,
    ) -> None:
        self.name = name
        self.params = params
        self.members = members
        self.nullable = nullable
        self.scalars = scalars
        self.signature = signature
        self.tunables = tuple(n for n, p in params.items() if p.tunable and p.init)
        named = {n for n, p in params.items() if p.array}
        for m in self.operands:
            if m.streamed:
                named |= _names(m.obj_dims) | _names(m.per or ())
                if isinstance(m.declared_dtype, OperatorParam):
                    named.add(m.declared_dtype.name)
                if m.when is not None:
                    named.add(m.when.reads.name)
            if m.streamed and m.declared_coded is not False:
                # A coded obj_shape reads the row's length.
                named |= _names(m.dims[-1:])
            for given in (m.declared_coded, m.declared_capacity):
                if isinstance(given, OperatorParam):
                    named.add(given.name)
        self.key = tuple(n for n in params if n in named)

    @property
    def operands(self) -> tuple[_Operand, ...]:
        return tuple(m for m in self.members if isinstance(m, _Operand))

    @property
    def per_calls(self) -> tuple[PerCallMember, ...]:
        return tuple(m for m in self.members if isinstance(m, PerCallMember))

    @staticmethod
    def _of_class(owner: type, library: type) -> Declaration:
        """Return what class ``owner``'s body, just run, declares.

        Args:
            owner: The operator class.
            library: The base whose attributes the library reads; a
                parameter or member may not hide one of them.

        Returns:
            The class's parameters, in base-first order, and its members.

        Raises:
            TypeError: The class breaks a declaration rule; the message names it.
        """
        hints = inspect.get_annotations(owner, eval_str=True)
        for name, value in vars(owner).items():
            if name in hints and isinstance(value, Member):
                raise TypeError(
                    f"{owner.__name__}.{name}: members are declared without an "
                    f"annotation; annotating one makes it a constructor argument"
                )
            if (isinstance(value, (OperatorParam, Member))) and any(
                name in vars(b) or name in inspect.get_annotations(b)
                for b in library.__mro__
            ):
                raise TypeError(
                    f"{owner.__name__}.{name} hides {library.__name__}.{name}, which the library reads; name it otherwise"
                )
            if isinstance(value, OperatorParam) and name not in hints:
                raise TypeError(
                    f"{owner.__name__}.{name}: annotate the parameter with its type, `{name}: int = {value!r}`"
                )
        for name, hint in hints.items():
            if (
                not isinstance(vars(owner).get(name), OperatorParam)
                and hint is not ClassVar
                and get_origin(hint) is not ClassVar
            ):
                raise TypeError(
                    f"{owner.__name__}.{name}: an annotated attribute is a param(), a tunable() or a ClassVar"
                )
        params: dict[str, OperatorParam] = {}
        nullable: set[str] = set()
        for klass in reversed(owner.__mro__):
            for name, value in vars(klass).items():
                if isinstance(value, OperatorParam):
                    params[name] = value
            base = vars(klass).get("declaration")
            if klass is not owner and isinstance(base, Declaration):
                nullable |= base.nullable
        for name, value in vars(owner).items():
            inherited = params.get(name)
            if (
                inherited is not None
                and inherited.owner is not owner
                and not isinstance(
                    value,
                    (
                        OperatorParam,
                        property,
                        classmethod,
                        staticmethod,
                        FunctionType,
                        type,
                    ),
                )
            ):
                raise TypeError(
                    f"{owner.__name__}.{name} = {value!r} does not override the inherited "
                    f"parameter: redeclare it, `{name}: int = tunable(default={value!r}, init=False)`"
                )
        own = {n for n in hints if isinstance(vars(owner).get(n), OperatorParam)}
        nullable = (nullable - own) | {
            n for n in own if type(None) in get_args(hints[n])
        }

        # The most derived body's order wins for the members it declares;
        # inherited members it does not redeclare follow, in their own order.
        # A subclass hides an inherited member by assigning it None.
        members: dict[str, Member] = {}
        seen: set[str] = set()
        for klass in owner.__mro__:
            for name, value in vars(klass).items():
                if name not in seen:
                    seen.add(name)
                    if isinstance(value, Member):
                        members[name] = value

        for m in members.values():
            if m.owner is owner:
                Declaration._check(owner, m, nullable)
        return Declaration(
            owner.__name__, params, tuple(members.values()), frozenset(nullable)
        )

    @staticmethod
    def _check(owner: type, m: Member, nullable: set[str]) -> None:
        where = f"{owner.__name__}.{m.name}"
        if isinstance(m, PerCallMember):
            if m.bounds is not None and (
                not isinstance(m.bounds, OperatorParam)
                or _foreign(m.bounds, owner)
                or m.bounds.tunable
            ):
                raise TypeError(
                    f"{where}: per_call(bounds={m.bounds!r}) must name a param(), the one a call may bound"
                )
            return
        assert isinstance(m, _Operand)
        if m.like is not None and (
            not m.like.fills
            or m.like.when is not None
            or m.like.owner is None
            or not issubclass(owner, m.like.owner)
        ):
            raise TypeError(
                f"{where}: like={m.like!r} must be an input of {owner.__name__} with no when="
            )
        if any(None in (d.when_true, d.when_false) for d in _selects(m.dims)):
            raise TypeError(
                f"{where}: a Select() with a None branch picks no stream, so it is an obj_shape, not a dimension"
            )
        for s in _selects(m.dims):
            if (
                not isinstance(s.flag, Flag)
                or _foreign(s.flag.reads, owner)
                or s.flag.reads.tunable
            ):
                raise TypeError(
                    f"{where}: Select() flag {s.flag!r} must be a param() of {owner.__name__}; a host shape may not depend on tuning"
                )
        for leaf in _leaves(m.dims):
            if _foreign(leaf, owner):
                raise TypeError(
                    f"{where}: dimension {leaf!r} is not a param() of {owner.__name__} or an integer; declare an expression as a param()"
                )
            if isinstance(leaf, OperatorParam) and leaf.tunable:
                raise TypeError(
                    f"{where}: dimension {leaf.name} is a tunable(); a host shape may not depend on tuning"
                )
        optional = [
            d.name
            for d in m.dims
            if isinstance(d, OperatorParam) and d.name in nullable
        ]
        if len(optional) > 1:
            raise TypeError(
                f"{where}: at most one T | None dimension {optional}, since the rank tells whether it is present"
            )
        if m.when is not None and (
            not isinstance(m.when, Flag)
            or _foreign(m.when.reads, owner)
            or m.when.reads.tunable
        ):
            raise TypeError(
                f"{where}: when={m.when!r} must be a param(), the flag the operand exists under"
            )
        obj_dims = m.obj_dims or ()
        if any(
            None in (d.when_true, d.when_false)
            and (len(obj_dims) != 1 or d is not obj_dims[0])
            for d in _selects(obj_dims)
        ):
            raise TypeError(
                f"{where}: a Select() with a None branch is the whole obj_shape, the stream it gives or not"
            )
        for s in _selects(obj_dims):
            if not isinstance(s.flag, Flag) or _foreign(s.flag.reads, owner):
                raise TypeError(
                    f"{where}: obj_shape Select() flag {s.flag!r} is not a param() or a tunable() of {owner.__name__}"
                )
        for d in _leaves(obj_dims):
            if _foreign(d, owner):
                raise TypeError(
                    f"{where}: obj_shape dimension {d!r} is not a param(), a tunable() or an integer"
                )
        for ref in m.per or ():
            if not isinstance(ref, OperatorParam) or _foreign(ref, owner):
                raise TypeError(f"{where}: per={ref!r} must be a param() or tunable()")
        for keyword, given, kind in (
            ("coded", m.declared_coded, bool),
            ("capacity", m.declared_capacity, int),
        ):
            if isinstance(given, OperatorParam):
                if _foreign(given, owner):
                    raise TypeError(
                        f"{where}: {keyword}={given!r} is not a param() or a tunable() of {owner.__name__}"
                    )
            elif not isinstance(given, kind):
                raise TypeError(
                    f"{where}: {keyword}= takes a {kind.__name__} or a param(), not {given!r}"
                )

    def __repr__(self) -> str:
        """Return what was declared and inferred, a line a kind."""
        params = self.params
        given = [n for n, p in params.items() if not p.tunable and p.derive is None]
        derived = [n for n, p in params.items() if p.derive is not None]
        lines = [
            self.name,
            f"  params:   {', '.join(given) or '-'}",
            f"  derived:  {', '.join(derived) or '-'}",
            "  tunables: "
            + (", ".join(_tunable(params[n]) for n in self.tunables) or "-"),
            "  resolved: "
            + (
                ", ".join(n for n, p in params.items() if p.tunable and not p.init)
                or "-"
            ),
            *(f"  {_member(m)}" for m in self.members),
            f"  key:      ({', '.join(self.key)})",
        ]
        return "\n".join(lines)

    def infer(
        self,
        inputs: Mapping[str, Any],
        outputs: Sequence[Any] = (),
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return the parameters the operands' shapes give.

        Each declared dimension is a ``param()`` or a literal, so this is a
        lookup. An optional input's ``when=`` flag is true where ``inputs``
        names it.

        Args:
            inputs: The input shapes, by operand name.
            outputs: The shapes of caller-supplied outputs, in declaration
                order.
            **kwargs: Construction arguments; the dimensions and flags among
                them pin values and are checked for agreement.

        Returns:
            ``{param: value}``: the pinned and the inferred parameters, and
            the operand flags.

        Raises:
            TypeError: The operands are not the declared ones.
            ValueError: A shape disagrees with the declaration or another
                operand.
        """
        operands = self.operands
        names = set(self.params)
        for m in operands:
            names |= _names(m.dims)
        given = {k: v for k, v in kwargs.items() if k in names}
        # An optional input's presence says whether its flag holds: a bare
        # param() is then true or false, and a Match is its value only where
        # it holds.
        held: dict[Flag, bool] = {}
        flags: dict[str, Any] = {}
        for m in operands:
            if not m.fills or m.when is None:
                continue
            flag, has = m.when.reads.name, m.name in inputs
            where = (
                f"{flag} is {m.when.value!r}"
                if isinstance(m.when, Match)
                else f"{flag} is true"
            )
            if held.setdefault(m.when, has) != has:
                raise TypeError(
                    f"{self.name}: the operands {m.when!r} brings are given together"
                    if isinstance(m.when, Match)
                    else f"{self.name}: the operands {flag}= brings are given together"
                )
            if flag in given and m.when.holds(given[flag]) != has:
                raise TypeError(
                    f"{self.name}({flag}={given[flag]!r}) takes {m.name}="
                    if not has
                    else f"{self.name}: {m.name}= is an operand only where {where}"
                )
            if not isinstance(m.when, Match):
                flags[flag] = has
            elif has and flags.setdefault(flag, m.when.value) != m.when.value:
                raise TypeError(
                    f"{self.name}: {m.name}= is an operand only where {where}, "
                    f"but another operand given needs {flag} to be {flags[flag]!r}"
                )
        given |= flags
        # An operand's flag left out is its default; a computed one reads the
        # parameters given or plainly defaulted, and is unknown, so false,
        # where it reads any other or one still None.
        known = SimpleNamespace(
            **{
                n: p.default
                for n, p in self.params.items()
                if p.default is not MISSING and not isinstance(p.default, FunctionType)
            }
            | given
        )
        decided: dict[str, Any] = {}
        for m in operands:
            if m.when is None:
                continue
            name, default = m.when.reads.name, m.when.reads.default
            if name in given:
                decided[name] = given[name]
            elif isinstance(default, FunctionType):
                try:
                    decided[name] = default(known)
                # A parameter it reads is unknown here, or None until given.
                except (AttributeError, TypeError):
                    pass
            elif default is not MISSING:
                decided[name] = default
        present = {
            m.name
            for m in operands
            if m.when is None
            or (
                m.when.reads.name in decided
                and m.when.holds(decided[m.when.reads.name])
            )
        }
        ins = [m for m in operands if m.fills and m.name in present]
        if [m.name for m in ins] != list(inputs):
            raise TypeError(
                f"{self.name} takes {len(ins)} operand(s) ({', '.join(m.name for m in ins)}), got {len(inputs)}"
            )
        for m in operands:
            if outputs and not m.fills and m.when is not None:
                if m.when.reads.name not in decided:
                    raise ValueError(
                        f"{self.name}: {m.when.reads.name} decides whether {m.name} is an output and has no default; pass it explicitly"
                    )
        outs = [m for m in operands if not m.fills and m.name in present]
        if outputs and len(outputs) != len(outs):
            raise TypeError(
                f"{self.name} produces {len(outs)} output(s) ({', '.join(m.name for m in outs)}), got {len(outputs)}"
            )
        bound: dict[str, Any] = dict(given)
        # Each dimension an operand's shape gives: (param, value, where).
        found: list[tuple[OperatorParam, int | None, str]] = []
        for m, shape in [(m, inputs[m.name]) for m in ins] + list(zip(outs, outputs)):
            shape = tuple(int(s) for s in shape)
            dims = list(m.dims)
            at = next(
                (
                    i
                    for i, d in enumerate(dims)
                    if isinstance(d, OperatorParam) and d.name in self.nullable
                ),
                None,
            )
            if at is not None:
                optional = dims.pop(at)
                if len(shape) == len(dims) + 1:
                    found.append((optional, shape[at], f"{m.name}.shape[{at}]"))
                    shape = shape[:at] + shape[at + 1 :]
                elif len(shape) == len(dims):
                    found.append((optional, None, f"{m.name} (rank {len(shape)})"))
                else:
                    raise ValueError(
                        f"{self.name}: operand {m.name} has rank {len(shape)}, declared {m!r}"
                    )
            expanded: list = []
            while dims:
                d = dims.pop(0)
                if not isinstance(d, Select):
                    expanded.append(d)
                    continue
                value = bound.get(d.flag.reads.name, d.flag.reads.default)
                if value is MISSING or isinstance(value, FunctionType):
                    raise ValueError(
                        f"{self.name}: {d.flag.reads.name} selects {m.name}'s shape and has no default; pass it explicitly"
                    )
                branch = d.when_true if d.flag.holds(value) else d.when_false
                assert branch is not None
                dims[:0] = branch
            dims = expanded
            if len(dims) == 1 and len(shape) != 1:
                # A flat operand takes a tensor of any rank: its one
                # dimension is the element count.
                shape = (math.prod(shape),)
            if len(shape) != len(dims):
                raise ValueError(
                    f"{self.name}: operand {m.name} has rank {len(shape)} {shape}, declared rank {len(dims)} {m!r}"
                )
            for i, (d, n) in enumerate(zip(dims, shape)):
                if isinstance(d, OperatorParam):
                    found.append((d, n, f"{m.name}.shape[{i}]"))
                elif int(d) != n:
                    raise ValueError(
                        f"{self.name}: operand {m.name}.shape[{i}] is {n}, declared {d}"
                    )
        for m, shape in zip(outs, outputs):
            if m.like is None:
                continue
            like = tuple(inputs[m.like.name])
            if tuple(shape) != like:
                raise ValueError(
                    f"{self.name}: output {m.name} is {tuple(shape)}, but shaped like {m.like.name}, {like}"
                )
        origin = {k: "given" for k in given}
        for ref, value, where in found:
            if ref.name in bound and bound[ref.name] != value:
                raise ValueError(
                    f"{self.name}: {ref.name} is {value} from {where} but {bound[ref.name]} from {origin[ref.name]}"
                )
            bound[ref.name] = value
            origin.setdefault(ref.name, where)
        return bound


def _tunable(p: OperatorParam) -> str:
    """Return a tunable and its domain in a few words."""
    domain = p.domain
    if domain is None:
        return p.name
    if isinstance(domain, type) and issubclass(domain, Enum):
        text = "{" + ", ".join(m.name for m in domain) + "}"
    elif isinstance(domain, tuple):
        text = "{" + ", ".join(map(repr, domain)) + "}"
    else:
        func = domain.func if isinstance(domain, functools.partial) else domain
        text = "f(op, dev)" if func.__name__ == "<lambda>" else func.__name__
    return f"{p.name} in {text}"


def _member(m: Member) -> str:
    """Return a member's kind, name and, for an operand, its symbolic shape."""
    if isinstance(m, _Operand):
        per = "" if m.per is None else f" per [{', '.join(map(_text, m.per))}]"
        return f"{type(m).__name__:<9} {m.name} [{', '.join(map(_text, m.dims))}]{per}"
    if isinstance(m, PerCallMember) and m.count is not None:
        count = m.count if isinstance(m.count, int) else "f(op)"
        return f"{'per_call':<9} {m.name}[{count}]"
    return f"{'per_call':<9} {m.name}"
