# params.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The words an operator's class body declares its values with.

``M: int = param()`` is a compile-time parameter, ``tile: int = tunable()`` one
a tuner may choose, and ``n = per_call(np.int32)`` a value that may change
every call. Each stays the class attribute it was written as, so ``In(M, K)``
captures ``M`` itself and ``GEMM.M`` names the parameter. On an instance,
``op.M`` is the integer, held in the instance's own ``__dict__``.
"""

from __future__ import annotations

import copy
import functools
import sys
import types
from abc import ABC, abstractmethod
from dataclasses import MISSING, dataclass
from enum import Enum
from typing import Any, Callable, overload

if sys.version_info >= (3, 11):
    from typing import Self
else:
    from typing_extensions import Self

import numpy as np


class Flag(ABC):
    """What a ``Select`` or a ``when=`` decides by: a parameter and when it holds."""

    @property
    @abstractmethod
    def reads(self) -> "OperatorParam":
        """The parameter whose value decides."""

    @abstractmethod
    def holds(self, value: Any) -> bool:
        """Return whether the flag holds where its parameter is ``value``."""


class OperatorParam(Flag):
    """What ``param()`` and ``tunable()`` return: a parameter of its class.

    Attributes:
        default: The value when the caller gives none, a function of the
            operator computing it, or ``MISSING`` for a required argument.
            A tunable's default is its starting value, None for one
            ``resolve`` fills.
        derive: A function of the operator a given value must equal, and
            the value when none is given; or None.
        array: The cores read it, though no operand's shape names it.
        repr: It is in the operator's repr and device symbols.
        init: It is a constructor argument.
        tunable: A tuner may choose it.
        domain: A tunable's search space, or None.
        exact: Every value of it computes bit-identical results.
        optional: A tunable whose resolved value may be None, which its
            operator's repr and keys leave out.
    """

    def __init__(
        self, *, default, derive, array, repr, init, tunable, domain, exact, optional
    ):
        self.default = default
        self.derive = derive
        self.array = array
        self.repr = repr
        self.init = init
        self.tunable = tunable
        self.domain = domain
        self.exact = exact
        self.optional = optional
        self.name = ""
        self.owner: type | None = None

    def __set_name__(self, owner: type | None, name: str) -> None:
        self.name = name
        self.owner = owner

    def __get__(self, op, owner=None):
        # An instance holds every parameter in its __dict__, which a non-data
        # descriptor gives way to; only the layout copy, which holds just the
        # key, falls through to here.
        if op is None:
            return self
        raise AttributeError(
            f"{type(op).__name__}.build() reads {self.name}, which is not in the "
            f"core-layout key; declare it param(array=True)"
        )

    def __repr__(self) -> str:
        return f"<{'tunable' if self.tunable else 'param'} {self.name}>"

    @property
    def reads(self) -> "OperatorParam":
        """As a flag, the parameter itself."""
        return self

    def holds(self, value: Any) -> bool:
        """As a flag, it holds where its value is true."""
        return bool(value)


@dataclass(frozen=True, eq=True)
class Match(Flag):
    """A flag that holds where a parameter has one value.

    ``Select(Match(mode, Mode.ONLINE), (Q, K), (B,))`` or ``In(...,
    when=Match(mode, Mode.ONLINE))`` decide by ``mode`` being
    ``Mode.ONLINE``; a bare ``mode`` would decide by its truth, which every
    ``StrEnum`` value has.

    Attributes:
        param: The ``param()`` it reads.
        value: The value it holds at.
    """

    param: OperatorParam
    value: Any

    @property
    def reads(self) -> OperatorParam:
        """The parameter whose value decides."""
        return self.param

    def holds(self, value: Any) -> bool:
        """Return whether ``value`` is the one it holds at."""
        return value == self.value

    def __repr__(self) -> str:
        return f"Match({self.param.name}, {self.value!r})"


def param(
    *,
    default: Any = MISSING,
    derive: Callable[[Any], Any] | None = None,
    array: bool = False,
    repr: bool = True,
    init: bool = True,
) -> Any:
    """Declare a compile-time parameter.

    The caller gives it, or the operands' shapes infer it.

    Args:
        default: The value when neither the caller nor an operand gives one.
            A ``lambda`` or ``def`` is a function of the operator computing
            it; anything else, a type included, is the value.
        derive: A function of the operator: the value when none is given,
            and what a given one must equal.
        array: The cores read it (a kernel scalar, a flag the build branches
            on) though no operand's shape, dtype or presence names it.
        repr: It is in the operator's repr and device symbols.
        init: It is a constructor argument.

    Returns:
        The ``OperatorParam`` the class body binds to the parameter's name.

    Raises:
        TypeError: Both `default` and `derive` are given, or `default` is a
            list, dict or set, which every instance would share.
    """
    if default is not MISSING and derive is not None:
        raise TypeError("param(default=, derive=): give one, not both")
    if isinstance(default, (list, dict, set)):
        raise TypeError(
            f"param(default={default!r}) would be shared by every instance; give default=lambda op: {default!r}"
        )
    return OperatorParam(
        default=default,
        derive=derive,
        array=array,
        repr=repr,
        init=init,
        tunable=False,
        domain=None,
        exact=True,
        optional=False,
    )


def tunable(
    *,
    default: Any = None,
    domain: Any = None,
    repr: bool = True,
    init: bool = True,
    exact: bool = True,
    optional: bool = False,
) -> Any:
    """Declare a compile-time parameter a tuner may search.

    ``resolve`` fills it for the device when the caller does not. The cores
    always read it.

    With ``optional=True`` None is a value of its own, the one an operator
    built before the tunable existed has: resolving may leave it None, and
    the operator's repr and keys leave a None out, so such an operator keeps
    its name and key. A tuple ``domain`` may list None to search it.

    With ``init=False`` it is no constructor argument: a value ``resolve``
    computes, or a subclass's fixed value of an inherited tunable.

    Args:
        default: The starting value; None means ``resolve`` fills it.
        domain: The values a tuner searches: a tuple, an ``Enum`` class, or
            a function ``(op, dev, start) -> tuple`` such as `widths`. None
            is not searched.
        repr: It is in the operator's repr and device symbols.
        init: It is a constructor argument.
        exact: Every value computes bit-identical results. False where a
            value regroups or rounds the arithmetic (a vector width that
            splits a sum, a reduction's tiling), so a tuner holds a moved
            value to no input worse than before rather than to bit identity.
        optional: None is a legal resolved value, left out of the
            operator's repr and keys.

    Returns:
        The ``OperatorParam`` the class body binds to the parameter's name.

    Raises:
        TypeError: `domain` is none of those, or a tuple listing None for a
            tunable that is not optional.
    """
    if not (
        domain is None
        or isinstance(domain, tuple)
        or (isinstance(domain, type) and issubclass(domain, Enum))
        or isinstance(domain, (types.FunctionType, functools.partial))
    ):
        raise TypeError(
            f"tunable(domain={domain!r}): give a tuple, an Enum or a function "
            f"(op, dev, start) -> tuple"
        )
    if isinstance(domain, tuple) and None in domain and not optional:
        raise TypeError(
            f"tunable(domain={domain!r}) lists None, which only an "
            f"optional=True tunable may resolve to"
        )
    return OperatorParam(
        default=default,
        derive=None,
        array=True,
        repr=repr,
        init=init,
        tunable=True,
        domain=domain,
        exact=exact,
        optional=optional,
    )


class Member:
    """Base of what an operator's body declares unannotated.

    On an instance it reads as what the operator bound to its name.
    """

    name: str = ""
    owner: type | None = None
    when: Flag | None = None

    def __set_name__(self, owner: type | None, name: str) -> None:
        self.name = name
        self.owner = owner

    op = None

    def of(self, op) -> Self:
        """Return this member on ``op``."""
        bound = copy.copy(self)
        bound.op = op
        return bound

    @overload
    def __get__(self, op: None, owner: type | None = None) -> Self: ...
    @overload
    def __get__(self, op: object, owner: type | None = None) -> Any: ...
    def __get__(self, op, owner=None):
        if op is None:
            return self
        bound = vars(op).get("_bound", {})
        if self.name in bound:
            return bound[self.name]
        if self.when is not None and not self.when.holds(
            getattr(op, self.when.reads.name)
        ):
            raise AttributeError(
                f"{type(op).__name__}.{self.name} is declared when="
                + (
                    f"{self.when!r}, which does not hold on this instance"
                    if isinstance(self.when, Match)
                    else f"{self.when.reads.name}, which is False on this instance"
                )
            )
        raise AttributeError(f"{type(op).__name__}.{self.name} is not bound yet")


class PerCallMember(Member):
    """What ``per_call()`` returns: a value that may change every call.

    Attributes:
        dtype: Its integer type.
        derive: A function of the operator computing it once per build, or
            None for one every call gives.
        bounds: The parameter it bounds: a call may give a smaller value,
            and the build is sized for the parameter's.
        count: None for a single value; a positive int, or a function of
            the operator computing one, for a short fixed-length vector of
            that many words instead -- a row block's causal or window edge,
            where one scalar does not hold for every row. ``derive``, given
            with ``count``, returns that many host values, not one.
    """

    def __init__(
        self,
        dtype: Any,
        derive: Callable[[Any], Any] | None,
        bounds: OperatorParam | None,
        count: int | Callable[[Any], int] | None = None,
    ) -> None:
        self.dtype = dtype
        self.derive = derive
        self.bounds = bounds
        self.count = count


def per_call(
    dtype: Any = np.int32,
    *,
    derive: Callable[[Any], Any] | None = None,
    bounds: Any = None,
    count: int | Callable[[Any], int] | None = None,
) -> Any:
    """Declare a value the cores read that may change every call without a rebuild.

    A value no build fixes (no `derive`, no `bounds`) is given every call:
    an operator with a dispatch library takes it as a dispatch scalar,
    which rebuilds the instruction stream around it. ``count`` makes it a
    vector of that many words instead of one, each its own per-call integer.

    Args:
        dtype: An integer type.
        derive: A function of the operator computing it once per build; with
            ``count``, it returns that many host values, not one.
        bounds: A ``param()`` this value bounds per call: ``valid =
            per_call(bounds=M)``.
        count: None for a single value; a positive int, or a function of the
            operator computing one, for a fixed-length vector of words.

    Returns:
        The ``PerCallMember`` the class body binds to the value's name.

    Raises:
        TypeError: `dtype` is not an integer type, both `derive` and
            `bounds` are given, both `bounds` and `count` are given (a
            vector bounds no single parameter, one word at a time), or
            `count` is neither a callable nor a positive int.
    """
    if np.dtype(dtype).kind not in "iu":
        raise TypeError(
            f"per_call({np.dtype(dtype).name}): a per-call value is an integer, "
            f"since the scratchpad encoding zeroes the top two bits of a word"
        )
    if derive is not None and bounds is not None:
        raise TypeError("per_call(derive=, bounds=): give one, not both")
    if count is not None and bounds is not None:
        raise TypeError(
            "per_call(count=, bounds=): a vector bounds no single param(), one "
            "word at a time"
        )
    if count is not None and not callable(count):
        bad = (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or count < 1
        )
        if bad:
            raise TypeError(
                f"per_call(count={count!r}): give a positive int or a "
                "function of the operator computing one"
            )
    return PerCallMember(dtype, derive, bounds, count)


@dataclass(frozen=True)
class Select:
    """A shape chosen by a flag the caller gives or defaults, never inferred.

    ``Select(b_col_maj, (N, K), (K, N))``. As an operand's whole
    ``obj_shape``, a None branch is no stream: ``Select(feed_b, (K,), None)``.
    """

    # A class body's param() (its truth decides) or a Match of one.
    flag: Any
    when_true: tuple | None
    when_false: tuple | None

    def branch(self, op) -> tuple | None:
        """Return the dimensions the flag picks on ``op``."""
        value = getattr(op, self.flag.reads.name)
        if value is None:
            raise ValueError(
                f"{self.flag.reads.name} is None; a Select() on it needs a resolved operator"
            )
        return self.when_true if self.flag.holds(value) else self.when_false


def resolve(dims: tuple, op) -> tuple[int, ...]:
    """Return ``dims`` on ``op``: each ``Select`` the branch its flag picks.

    A parameter annotated ``T | None`` that is None on ``op`` is left out.

    Args:
        dims: Integers, parameters and ``Select``s.
        op: The operator whose parameters they read.

    Returns:
        The integer dimensions.

    Raises:
        ValueError: Any other dimension is None: an unresolved tunable, or a
            parameter nothing set.
    """
    out: list[int] = []
    for d in dims:
        if isinstance(d, Select):
            branch = d.branch(op)
            if branch is None:
                raise TypeError(
                    "a Select() with a None branch picks no stream, not a dimension"
                )
            out.extend(resolve(branch, op))
        elif not isinstance(d, OperatorParam):
            out.append(int(d))
        elif (value := getattr(op, d.name)) is not None:
            out.append(int(value))
        elif d.tunable:
            raise ValueError(
                f"{d.name} is None: resolve the operator first (resolved(dev))"
            )
        elif d.name not in op.declaration.nullable:
            raise ValueError(
                f"{d.name} is None; it must be set before the shape resolves"
            )
    return tuple(out)


def _text(d) -> str:
    """Return a declared dimension as its declaration spells it."""
    if isinstance(d, Select):
        true, false = (
            "None" if b is None else f"({', '.join(map(_text, b))})"
            for b in (d.when_true, d.when_false)
        )
        return f"Select({_text(d.flag)}, {true}, {false})"
    return d.name if isinstance(d, OperatorParam) else repr(d)


def widths(op, dev, start: int) -> tuple[int, ...]:
    """Return the widths a count of columns, channels or cores may take.

    They are ``start`` and every power of two up to ``dev``'s columns, widest
    first: ``tunable(domain=widths)``.

    Args:
        op: The operator, unused: a domain function's first argument.
        dev: The device whose columns bound the widths.
        start: The tunable's default, always included.

    Returns:
        The widths, widest first.
    """
    powers = {1 << i for i in range(dev.cols.bit_length())}
    return tuple(sorted({start, *powers}, reverse=True))


def divisors(
    start: int,
    of: int,
    step: int = 1,
    cap: int | None = None,
    span: int | None = None,
) -> tuple[int, ...]:
    """Return ``start`` times each power of two that fits, largest first.

    A domain function returns it:
    ``tunable(domain=lambda op, dev, t: divisors(t, of=op.K, step=64))``.

    Args:
        start: The tunable's default.
        of: What each value divides.
        step: What each value is a multiple of.
        cap: The largest value, if any.
        span: The most octaves a value may be from ``start``, if bounded.

    Returns:
        The values, largest first.
    """
    found = [start]
    value, octave = start * 2, 1
    while (
        of % value == 0
        and (cap is None or value <= cap)
        and (span is None or octave <= span)
    ):
        found.insert(0, value)
        value, octave = value * 2, octave + 1
    value, octave = start, 1
    while (
        value % 2 == 0 and (value // 2) % step == 0 and (span is None or octave <= span)
    ):
        value, octave = value // 2, octave + 1
        if of % value == 0 and (cap is None or value <= cap):
            found.append(value)
    return tuple(found)
