# test_compilabledesign.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# RUN: %pytest %s
"""Unit tests for CompilableDesign pure-logic surfaces — no NPU required.

Tests that exercise compile() or end-to-end kernel execution live in
test/python/npu/test_iron_jit_e2e.py (requires a host runtime backend).
"""

import builtins
import functools
import importlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import CodeType

import numpy as np
import pytest
import aie.utils.compile.jit.compilabledesign as compilabledesign_module
from aie.extras.context import mlir_mod_ctx
from aie.iron import DeviceConfiguration, Program, Runtime, kernels
from aie.iron.algorithms import _pipeline
from aie.iron.algorithms import kernel_design as kd
from aie.iron.device import NPU1Col1, NPU2Col1
from aie.iron.kernel import ExternalFunction, Kernel
from aie.utils.jit import jit
from aie.utils.compile.jit import _hash as _hash_mod
from aie.utils.compile.jit._dma_size_parser import parse_dma_sizes
from aie.utils.compile.jit._hash import _compute_recipe_hash
from aie.utils.compile.jit.compilabledesign import CompilableDesign, _compute_hash
from aie.utils.compile.jit.context import get_compile_arg
from aie.utils.compile.jit.markers import CompileTime, DispatchTime, In, InOut, Out
from aie.utils.hostruntime import set_current_device


@pytest.fixture(autouse=True)
def bound_device():
    """Bind a device for each test, so none opens the NPU to find one."""
    with set_current_device(NPU2Col1()):
        yield


# ---------------------------------------------------------------------------
# Shared generator factories
# ---------------------------------------------------------------------------


def _gemm_gen():
    def gemm(
        a: In,
        b: In,
        c: Out,
        *,
        M: CompileTime[int],
        K: CompileTime[int],
        N: CompileTime[int],
    ):
        pass

    return gemm


def _scalar_gen():
    def f(a: In, c: Out, alpha: float, *, N: CompileTime[int]):
        pass

    return f


def _inout_gen():
    def f(x: InOut, *, M: CompileTime[int]):
        pass

    return f


def _dispatch_gen():
    def f(a: In, c: Out, *, scale: DispatchTime[np.int32], N: CompileTime[int]):
        pass

    return f


def _variadic_gen():
    def stream(out: Out, *tensors: In, N: CompileTime[int]):
        pass

    return stream


def _in_process(script, **env):
    """Run `script` in a new interpreter and return the JSON it prints last.

    The toolchain is configured through the environment, so a test of how
    it is found starts a process with that environment rather than editing
    this one. `env` is applied on top of this process's; None unsets a name.
    The script can import this file's generator factories.
    """
    environment = dict(os.environ)
    for name, value in env.items():
        if value is None:
            environment.pop(name, None)
        else:
            environment[name] = value
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import json, sys\nsys.path.insert(0, {str(Path(__file__).parent)!r})\n"
            + textwrap.dedent(script),
        ],
        capture_output=True,
        text=True,
        env=environment,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


# ---------------------------------------------------------------------------
# Construction defaults
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "attr,expected",
    [
        ("use_cache", True),
        ("compile_kwargs", {}),
        ("compile_flags", ()),
        ("aiecc_flags", ()),
        ("source_files", ()),
        ("include_paths", ()),
        ("object_files", ()),
    ],
)
def test_construction_default(attr, expected):
    d = CompilableDesign(_gemm_gen())
    assert getattr(d, attr) == expected


def test_compile_kwargs_none_becomes_empty_dict():
    d = CompilableDesign(_gemm_gen(), compile_kwargs=None)
    assert d.compile_kwargs == {}


# ---------------------------------------------------------------------------
# Construction: param categorisation stored on the object
# ---------------------------------------------------------------------------


def test_compile_params_classified():
    d = CompilableDesign(_gemm_gen())
    assert d.compile_params == ["M", "K", "N"]


def test_tensor_params_classified():
    d = CompilableDesign(_gemm_gen())
    assert d.tensor_params == ["a", "b", "c"]


def test_scalar_params_classified():
    d = CompilableDesign(_scalar_gen())
    assert d.scalar_params == ["alpha"]


def test_inout_classified_as_tensor():
    d = CompilableDesign(_inout_gen())
    assert d.tensor_params == ["x"]


def test_dispatch_params_classified():
    d = CompilableDesign(_dispatch_gen())
    assert d.dispatch_params == ["scale"]
    # DispatchTime[T] params must not also land in scalar_params or compile_params.
    assert d.scalar_params == []
    assert d.compile_params == ["N"]


def test_variadic_tensor_list_takes_the_remaining_positionals():
    """``*tensors: In`` is one tensor parameter for every positional the named ones leave."""
    d = CompilableDesign(_variadic_gen(), compile_kwargs={"N": 4})
    assert d.tensor_params == ["out", "tensors"]
    assert d.variadic_tensor_param == "tensors"
    kernel = Kernel("k", "k.o")
    assert d.split_runtime_args(("o", "a", kernel, "b"), {}) == (["o", "a", "b"], {})
    assert d.split_runtime_args(("o",), {}) == (["o"], {})
    assert [d._tensor_arg_name(i) for i in range(3)] == [
        "out",
        "tensors[0]",
        "tensors[1]",
    ]
    d.expected_tensor_sizes = [32, 32, 32]
    ok, bad = np.zeros(1, np.int32), np.zeros(2, np.int32)
    d.validate_tensor_args([ok, ok, ok])
    with pytest.raises(RuntimeError, match=r"'tensors\[1\]' covers 8 bytes"):
        d.validate_tensor_args([ok, ok, bad])
    assert CompilableDesign(_gemm_gen()).variadic_tensor_param is None

    def scalars(a: In, *args, N: CompileTime[int]):
        pass

    with pytest.raises(TypeError, match=r"\*args must be annotated In, Out or InOut"):
        CompilableDesign(scalars, compile_kwargs={"N": 4})


def test_path_generator_has_empty_param_lists():
    d = CompilableDesign(Path("/nonexistent/design.mlir"))
    assert d.compile_params == []
    assert d.tensor_params == []
    assert d.dispatch_params == []
    assert d.scalar_params == []


@pytest.mark.parametrize("actual_count", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("implicit_count", [0, 1, 2])
@pytest.mark.parametrize("cache_hit", [False, True])
def test_runtime_tensor_count_matches_compiled_signature(
    tmp_path, actual_count, implicit_count, cache_hit
):
    signature = ["%out: memref<4xi32>", "%a: memref<4xi32>", "%b: memref<4xi32>"]
    signature += ["%scale: i32"]
    signature += [f"%trace{i}: memref<1024xi8>" for i in range(implicit_count)]
    (tmp_path / "input_with_addresses.mlir").write_text(
        "module { aie.device(npu1) { aie.runtime_sequence("
        + ", ".join(signature)
        + ") { } } }"
    )
    sizes = parse_dma_sizes(tmp_path)
    assert sizes == [128] * 3 + [8192] * implicit_count
    design = CompilableDesign(_variadic_gen(), compile_kwargs={"N": 4})
    if not cache_hit:
        design.expected_tensor_sizes = sizes
    tensors = [np.zeros(4, np.int32) for _ in range(actual_count)]
    kwargs = dict(num_host_bos=len(sizes), implicit_tensor_count=implicit_count)
    if actual_count == 3:
        design.validate_tensor_args(tensors, **kwargs)
    else:
        with pytest.raises(
            RuntimeError, match=f"expects 3 tensor argument.*received {actual_count}"
        ):
            design.validate_tensor_args(tensors, **kwargs)


def test_runtime_tensor_count_distinguishes_empty_and_unavailable_signature():
    design = CompilableDesign(_variadic_gen(), compile_kwargs={"N": 0})
    tensor = np.zeros(1, np.int32)
    design.validate_tensor_args([tensor])
    design.expected_tensor_sizes = []
    design.validate_tensor_args([])
    with pytest.raises(RuntimeError, match="expects 0 tensor argument"):
        design.validate_tensor_args([tensor])


# ---------------------------------------------------------------------------
# Construction: paths normalised to Path objects
# ---------------------------------------------------------------------------


def test_source_files_strings_converted_to_paths():
    d = CompilableDesign(_gemm_gen(), source_files=["kernel.cc", "helper.cc"])
    assert all(isinstance(sf, Path) for sf in d.source_files)
    assert d.source_files[0].name == "kernel.cc"


def test_include_paths_strings_converted_to_paths():
    d = CompilableDesign(
        _gemm_gen(), include_paths=["/usr/include", "/opt/aie/include"]
    )
    assert all(isinstance(p, Path) for p in d.include_paths)


def test_object_files_strings_converted_to_paths():
    d = CompilableDesign(_gemm_gen(), object_files=["add.o", "mul.o"])
    assert all(isinstance(of, Path) for of in d.object_files)


def test_mixed_path_and_str_in_source_files():
    d = CompilableDesign(_gemm_gen(), source_files=[Path("a.cc"), "b.cc"])
    assert d.source_files[0] == Path("a.cc")
    assert d.source_files[1] == Path("b.cc")


# ---------------------------------------------------------------------------
# _generator_name
# ---------------------------------------------------------------------------


def test_generator_name_callable():
    gen = _gemm_gen()
    d = CompilableDesign(gen)
    assert d.generator_name == gen.__name__


def test_generator_name_path():
    p = Path("/some/dir/design.mlir")
    d = CompilableDesign(p)
    assert d.generator_name == str(p)


def test_generator_name_lambda():
    fn = lambda: None  # noqa: E731
    d = CompilableDesign(fn)
    assert "<lambda>" in d.generator_name


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------


def test_repr_contains_generator_name():
    gen = _gemm_gen()
    d = CompilableDesign(gen, compile_kwargs={"M": 512})
    r = repr(d)
    assert gen.__name__ in r
    assert "512" in r


def test_repr_contains_compile_kwargs():
    gen = _gemm_gen()
    d = CompilableDesign(gen, compile_kwargs={"M": 1024, "K": 256})
    r = repr(d)
    assert "1024" in r
    assert "256" in r


# ---------------------------------------------------------------------------
# _compute_hash / __hash__: stability and uniqueness
# ---------------------------------------------------------------------------


def test_hash_is_stable_across_two_constructions():
    gen = _gemm_gen()
    d1 = CompilableDesign(gen, compile_kwargs={"M": 512, "K": 256, "N": 128})
    d2 = CompilableDesign(gen, compile_kwargs={"M": 512, "K": 256, "N": 128})
    assert hash(d1) == hash(d2)


_SCALE_HELPER = """
DEPTH = 2


def depth():
    return DEPTH
"""

_SCALE_DESIGN = """
import numpy as np

import scale_flags
from aie.iron import ObjectFifo, Program, Runtime, Worker
from aie.iron.device import NPU2Col1
from aie.iron.kernel import ExternalFunction
from aie.utils.compile.jit.markers import CompileTime, In, Out
from scale_helper import depth

SOURCE = "void scale(int *a, int *b) {}"


def scale(a: In, b: Out, *, N: CompileTime[int]):
    ty = np.ndarray[(N,), np.dtype[np.int32]]
    kernel = ExternalFunction(
        "scale",
        object_file_name="scale.o",
        source_string=SOURCE,
        arg_types=[ty, ty],
        compile_flags=scale_flags.FLAGS,
    )
    of_in = ObjectFifo(ty, depth=depth())
    of_out = ObjectFifo(ty)

    def core_fn(of_in, of_out, kernel):
        elem_in = of_in.acquire(1)
        elem_out = of_out.acquire(1)
        kernel(elem_in, elem_out)
        of_in.release(1)
        of_out.release(1)

    worker = Worker(core_fn, [of_in.cons(), of_out.prod(), kernel])

    def sequence(a, b, a_in, b_out):
        a_in.fill(a)
        b_out.drain(b, wait=True)

    rt = Runtime(sequence, [ty, ty, of_in.prod(), of_out.cons()])
    return Program(NPU2Col1(), rt, workers=[worker]).resolve_program()
"""

_SCALE_FILES = {
    "scale_design": _SCALE_DESIGN,
    "scale_helper": _SCALE_HELPER,
    "scale_flags": "FLAGS = []\n",
}


@pytest.fixture
def scale_design(tmp_path):
    """A design whose generator, helper and kernel flags live in their own module files."""
    for name, text in _SCALE_FILES.items():
        (tmp_path / f"{name}.py").write_text(text)
    sys.path.insert(0, str(tmp_path))
    try:
        yield tmp_path, importlib.import_module("scale_design").scale
    finally:
        sys.path.remove(str(tmp_path))
        for name in _SCALE_FILES:
            sys.modules.pop(name, None)


@pytest.mark.parametrize(
    "module, old, new",
    [
        ("scale_helper", "DEPTH = 2", "DEPTH = 4  # deeper"),
        ("scale_flags", "FLAGS = []", 'FLAGS = ["-O1"]'),
        (
            "scale_design",
            "void scale(int *a, int *b) {}",
            "void scale(int *a, int *b) { *b = *a; }",
        ),
    ],
)
def test_cache_key_covers_the_sources_the_generator_reaches(
    scale_design, module, old, new
):
    """An edit to a module the generator reaches moves the key once it is imported."""
    tmp_path, gen = scale_design

    def key():
        return CompilableDesign(gen, compile_kwargs={"N": 64})._compute_cache_hash()

    path = tmp_path / f"{module}.py"
    before = key()
    path.write_text(path.read_text().replace(old, new))
    assert key() == before, "the key follows the code that runs, not the disk"
    importlib.reload(sys.modules[module])
    assert key() != before


def test_cache_key_covers_kernel_flags_mutated_in_place(scale_design):
    """Kernel flags read through a mutable module global move the key when mutated.

    Nothing on disk changes when a list the generator reads is edited in
    place, and the walk dropped containers entirely, so an entry cached
    before the edit was silently reused -- with the old kernel flags.
    """
    _, gen = scale_design
    flags = sys.modules["scale_flags"]

    def key():
        return CompilableDesign(gen, compile_kwargs={"N": 64})._compute_cache_hash()

    before = key()
    flags.FLAGS.append("-O2")
    assert key() != before


_SHAPE_STATE = (
    "CONFIG = []\n"
    "FLAGMAP = {'chosen': ['-DSTEP=1'], 'other': ['-DSTEP=2']}\n"
    "LEFT = ['-DA=1']\n"
    "RIGHT = ['-DB=1']\n"
    "TRIPLE = [LEFT, RIGHT, LEFT]\n"
    "SHARED = {'left': LEFT, 'right': LEFT}\n"
    "\n"
    "\n"
    "def first_helper():\n"
    "    return 1\n"
    "\n"
    "\n"
    "def second_helper():\n"
    "    return 2\n"
    "\n"
    "\n"
    "HELPERS = [first_helper, second_helper]\n"
    "\n"
    "\n"
    "def act(x):\n"
    "    return x\n"
    "\n"
    "\n"
    "FLAG_BY_OP = {act: '-DRELU', 'plain': '-DPLAIN'}\n"
)

# Each entry: (what the generator reads, how the structure changes without
# any leaf value changing).  The walk must record the SHAPE -- kind, length,
# key/value pairing, which value sits at which position -- not only leaves,
# or these mutations reuse a stale entry.
_SHAPE_MUTATIONS = [
    (
        "empty-shape",
        "list(shape_state.CONFIG)",
        lambda s: setattr(s, "CONFIG", [[]]),
    ),
    (
        "dict-pairing",
        "shape_state.FLAGMAP['chosen']",
        lambda s: setattr(
            s, "FLAGMAP", {"chosen": ["-DSTEP=2"], "other": ["-DSTEP=1"]}
        ),
    ),
    (
        "alias-repeat",
        "shape_state.TRIPLE",
        lambda s: setattr(s, "TRIPLE", [s.LEFT, s.RIGHT, s.RIGHT]),
    ),
    (
        "helper-order",
        "[h.__name__ for h in shape_state.HELPERS]",
        lambda s: setattr(s, "HELPERS", [s.second_helper, s.first_helper]),
    ),
    (
        "shared-subobject",
        "shape_state.SHARED['left'][0]",
        lambda s: s.LEFT.append("-DSHARED=1"),
    ),
    (
        "function-keyed-mapping",
        "shape_state.FLAG_BY_OP[shape_state.act]",
        lambda s: setattr(s, "FLAG_BY_OP", {s.act: "-DRELU2"}),
    ),
]


@pytest.mark.parametrize(
    "read_expr,mutate",
    [(m[1], m[2]) for m in _SHAPE_MUTATIONS],
    ids=[m[0] for m in _SHAPE_MUTATIONS],
)
def test_cache_key_covers_the_shape_of_a_read_container(tmp_path, read_expr, mutate):
    """A structural change to a read container moves the key with no leaf change.

    Recorded members alone cannot tell ``[]`` from ``[[]]``, one mapping
    pairing from its swap, ``[a, b, a]`` from ``[a, b, b]``, or ``[f, g]``
    from ``[g, f]`` -- yet a generator branching on ``len`` or indexing
    reads the difference.  Kind, length, pairing and position travel with
    the member digest.
    """
    (tmp_path / "shape_state.py").write_text(_SHAPE_STATE)
    (tmp_path / "shape_design.py").write_text(
        "import numpy as np\n"
        "\n"
        "import shape_state\n"
        "from aie.iron.kernel import ExternalFunction\n"
        "from aie.utils.compile.jit.markers import CompileTime, In, Out\n"
        "\n"
        'SOURCE = "void shape(int *a, int *b) {}"\n'
        "\n"
        "\n"
        "def shape(a: In, b: Out, *, N: CompileTime[int]):\n"
        "    ty = np.ndarray[(N,), np.dtype[np.int32]]\n"
        "    return ExternalFunction(\n"
        '        "shape",\n'
        '        object_file_name="shape.o",\n'
        "        source_string=SOURCE,\n"
        "        arg_types=[ty, ty],\n"
        f"        compile_flags={read_expr},\n"
        "    )\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        import shape_design

        state = sys.modules["shape_state"]

        def key():
            return CompilableDesign(
                shape_design.shape, compile_kwargs={"N": 64}
            )._compute_cache_hash()

        before = key()
        assert key() == before, "the key must be stable while nothing changes"
        mutate(state)
        assert key() != before
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("shape_design", None)
        sys.modules.pop("shape_state", None)


def _doubling_chain_source(depth):
    """Return a config chain source referencing its child twice per level.

    Each level references its child by name. Inlining the child text instead
    would double the source per level (depth 24 is ~400 MiB, and the parsed
    tree would share nothing but the TAIL leaf), so the walk -- not the
    sharing -- would be what the test measures.
    """
    lines = ["TAIL = ['-DLEAF=1']"]
    node = "TAIL"
    for level in range(depth):
        lines.append("L%d = {'left': %s, 'right': %s}" % (level, node, node))
        node = "L%d" % level
    lines.append("CHAIN = %s" % node)
    return "\n".join(lines) + "\n"


def test_cache_key_walks_a_shared_graph_once(tmp_path):
    """A config chain that references its child twice per level keys in bounded time.

    Per-path walking made the work grow with the number of paths (2**depth
    for the doubling chain), which the nesting bound never caps: depth 24
    exceeds this test's own subprocess timeout walked per path. Each
    object's content is now digested once per walk and memoized by id, so
    the chain keys in milliseconds however much it shares -- and the
    digest is content, so a fresh interpreter computes the same key.
    """
    depth = 24
    (tmp_path / "chain_state.py").write_text(_doubling_chain_source(depth))
    (tmp_path / "chain_design.py").write_text(
        "import numpy as np\n"
        "\n"
        "import chain_state\n"
        "from aie.iron.kernel import ExternalFunction\n"
        "from aie.utils.compile.jit.markers import CompileTime, In, Out\n"
        "\n"
        'SOURCE = "void chain(int *a, int *b) {}"\n'
        "\n"
        "\n"
        "def chain(a: In, b: Out, *, N: CompileTime[int]):\n"
        "    ty = np.ndarray[(N,), np.dtype[np.int32]]\n"
        "    return ExternalFunction(\n"
        '        "chain",\n'
        '        object_file_name="chain.o",\n'
        "        source_string=SOURCE,\n"
        "        arg_types=[ty, ty],\n"
        "        compile_flags=chain_state.CHAIN,\n"
        "    )\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        import chain_design

        state = sys.modules["chain_state"]

        def key():
            return CompilableDesign(
                chain_design.chain, compile_kwargs={"N": 64}
            )._compute_cache_hash()

        before = key()
        assert key() == before, "the key must be stable while nothing changes"
        state.TAIL.append("-O2")
        assert key() != before, "a shared leaf feeds every position it is read at"
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("chain_design", None)
        sys.modules.pop("chain_state", None)

    # A fresh interpreter walks the same graph (the file on disk) with new
    # ids and must land on the same key; walked per path this outlives the
    # timeout (2**depth).
    prog = (
        "import sys\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "import chain_design\n"
        # The file's autouse fixture binds a device for the in-process key;
        # the fresh interpreter must bind the same one or the artifact hash
        # carries a different target arch.
        "from aie.utils.hostruntime import set_current_device\n"
        "from aie.iron.device import NPU2Col1\n"
        "from aie.utils.compile.jit.compilabledesign import CompilableDesign\n"
        "with set_current_device(NPU2Col1()):\n"
        "    print(CompilableDesign(\n"
        "        chain_design.chain, compile_kwargs={'N': 64}\n"
        "    )._compute_cache_hash())\n"
    )
    fresh = subprocess.run(
        [sys.executable, "-c", prog], capture_output=True, text=True, timeout=60
    )
    assert fresh.returncode == 0, fresh.stderr
    assert fresh.stdout.strip() == before, "ids differ; the content must not"


def test_swapped_fileless_helpers_rekey_their_positions():
    """Swapping two same-named fileless helpers moves the key.

    Lambdas from one factory share a module and a qualname, so a position
    that binds only the name cannot tell a swap: ``OPS = [f, g]`` and
    ``OPS = [g, f]`` keyed identically while ``OPS[0]()`` selected different
    flags -- a stale binary served from the cache.  The position now binds
    the callable's code identity as well.
    """

    def source(first, second):
        return (
            "la = lambda: ['-DSTEP=1']\n"
            "lb = lambda: ['-DSTEP=2']\n"
            f"OPS = [{first}, {second}]\n"
            "def gen(a, b, N=None):\n"
            "    return OPS[0]()\n"
        )

    def key(src):
        # exec'd namespaces are file-less, as a notebook or -c design is.
        ns = {"__name__": "swapped_mod"}
        exec(src, ns)
        return _compute_recipe_hash(ns["gen"], {}, (), ())

    forward = key(source("la", "lb"))
    assert key(source("la", "lb")) == forward, "the same order must key alike"
    assert key(source("lb", "la")) != forward, "swapping them must move the key"


def test_cache_key_covers_mutable_class_level_state(tmp_path):
    """A file-backed class's mutable class attribute is keyed like instance state.

    ``class Config: FLAGS = [...]`` read as ``Config.FLAGS[0]`` reaches mutable
    state the file's stamp cannot see: the class object outlives its file's
    text, so appending to FLAGS must move the key.
    """
    (tmp_path / "class_state.py").write_text(
        "class Config:\n" "    FLAGS = ['-DSTEP=1']\n"
    )
    (tmp_path / "class_design.py").write_text(
        "import numpy as np\n"
        "\n"
        "import class_state\n"
        "from aie.iron.kernel import ExternalFunction\n"
        "from aie.utils.compile.jit.markers import CompileTime, In, Out\n"
        "\n"
        'SOURCE = "void k(int *a, int *b) {}"\n'
        "\n"
        "\n"
        "def k(a: In, b: Out, *, N: CompileTime[int]):\n"
        "    ty = np.ndarray[(N,), np.dtype[np.int32]]\n"
        "    return ExternalFunction(\n"
        '        "k",\n'
        '        object_file_name="k.o",\n'
        "        source_string=SOURCE,\n"
        "        arg_types=[ty, ty],\n"
        "        compile_flags=class_state.Config.FLAGS,\n"
        "    )\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        import class_design

        state = sys.modules["class_state"]

        def key():
            return CompilableDesign(
                class_design.k, compile_kwargs={"N": 64}
            )._compute_cache_hash()

        before = key()
        assert key() == before, "the key must be stable while nothing changes"
        state.Config.FLAGS.append("-O2")
        assert key() != before, "a class-level append must move the key"
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("class_design", None)
        sys.modules.pop("class_state", None)


def test_swapped_factory_closures_rekey_their_positions():
    """Factory closures share code and qualname but capture different flags.

    ``def make(flag): return lambda: [flag]`` products have identical code;
    only the closure cell differs.  Swapping them in a sequence must move
    the key or ``OPS[0]()`` keeps the old binary with the new flags.
    """

    def make(flag):
        return lambda: [flag]

    la, lb = make(1), make(2)

    def key(order):
        ns = {"__name__": "ops_mod", "OPS": order}
        exec("def gen(a, b, N=None):\n    return OPS[0]()\n", ns)
        return _compute_recipe_hash(ns["gen"], {}, (), ())

    forward = key([la, lb])
    assert key([la, lb]) == forward, "the same order must key alike"
    assert key([lb, la]) != forward, "swapping closures must move the key"


def test_class_digest_keys_private_state_too():
    """Class-level state is keyed conservatively, private names included.

    ``Config._FLAGS`` is configuration exactly like ``Config.FLAGS`` --
    skipping it would serve stale binaries.  Registries churning between
    compiles (``_instances``) cost a conservative rebuild, never a wrong
    binary; the mutation mask absorbs the generation-time churn.
    """

    class Config:
        FLAGS = ["-DSTEP=1"]
        _STEP = 1
        _instances = set()

    def key():
        ns = {"__name__": "cfg_mod", "Config": Config}
        exec("def gen(a, b, N=None):\n    return Config.FLAGS[0]\n", ns)
        return _compute_recipe_hash(ns["gen"], {}, (), ())

    before = key()
    Config._instances.add(object())
    assert key() != before, "private container state moves the key (conservative miss)"
    Config._STEP = 2
    assert key() != before, "private scalar state moves the key"
    Config._STEP = 1
    Config.FLAGS.append("-O2")
    assert key() != before, "public class state moves the key"


def test_generation_cache_key_follows_mutable_inputs(tmp_path):
    """The in-process generation cache must not outlive a mutable-input edit.

    ``_generation_cache_key`` keyed on device+full_elf only, so a design
    whose flag source changed between compiles would have been served the
    previously generated MLIR.  The recipe hash now rides the key.
    """
    (tmp_path / "gen_state.py").write_text("FLAGS = ['-DSTEP=1']\n")
    (tmp_path / "gen_design.py").write_text(
        "import numpy as np\n"
        "\n"
        "import gen_state\n"
        "from aie.iron.kernel import ExternalFunction\n"
        "from aie.utils.compile.jit.markers import CompileTime, In, Out\n"
        "\n"
        'SOURCE = "void k(int *a, int *b) {}"\n'
        "\n"
        "\n"
        "def k(a: In, b: Out, *, N: CompileTime[int]):\n"
        "    ty = np.ndarray[(N,), np.dtype[np.int32]]\n"
        "    return ExternalFunction(\n"
        '        "k",\n'
        '        object_file_name="k.o",\n'
        "        source_string=SOURCE,\n"
        "        arg_types=[ty, ty],\n"
        "        compile_flags=gen_state.FLAGS,\n"
        "    )\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        import gen_design

        design = CompilableDesign(gen_design.k, compile_kwargs={"N": 64})
        before = design._generation_cache_key(full_elf=False)
        sys.modules["gen_state"].FLAGS.append("-O2")
        after = design._generation_cache_key(full_elf=False)
        assert after != before, "an edit to a keyed input must rekey generation"
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("gen_design", None)
        sys.modules.pop("gen_state", None)


def test_mask_keepalive_covers_every_pinned_object():
    """The keepalive must hold every pinned id's object, across runs.

    The mask accumulates ids (mask.update(moved)); a keepalive that only
    holds the latest run's objects would let an earlier pin's object die
    and its id be reused -- masking a new object with a dead pin.
    """
    from aie.utils.compile.jit import _hash as hash_mod

    calls = {"n": 0}
    lists = [[], []]

    def gen():
        lists[calls["n"] % 2].append(1)
        calls["n"] += 1
        return None

    with hash_mod._mask_generator_mutations(gen):
        gen()
    with hash_mod._mask_generator_mutations(gen):
        gen()
    keep = getattr(gen, "__iron_key_mask_keepalive__")
    assert lists[0] in keep.values() and lists[1] in keep.values()


def test_self_referential_closure_terminates():
    """A closure capturing itself must not recurse the position identity.

    ``def make(): def f(): return f; return f`` puts ``f`` in its own
    closure; describing the cell used to recurse without end.  The
    re-entrant frame now contributes code identity only.
    """

    def make():
        def f():
            return f

        return f

    f = make()
    ns = {"__name__": "rec_mod", "f": f}
    exec("def gen(a, b, N=None):\n    return f()\n", ns)
    h = _compute_recipe_hash(ns["gen"], {}, (), ())
    assert isinstance(h, str) and h


def test_walk_survives_objects_with_refusing_getattr():
    """Objects whose __getattr__ refuses must not crash the key.

    DispatchTime placeholders refuse every attribute access as a
    generation-time guard; left in a walked container (a test-harness
    ``retained`` list, say), the instance walk's ``__dict__`` probe fired
    that guard.  The walk now asks the type's own storage.
    """

    class Guarded:
        __slots__ = ()

        def __getattr__(self, name):
            raise TypeError("refused")

    cfg = {"items": [Guarded()]}
    ns = {"__name__": "guard_mod", "cfg": cfg}
    exec("def gen(a, b, N=None):\n    return cfg['items'][0]\n", ns)
    h1 = _compute_recipe_hash(ns["gen"], {}, (), ())
    h2 = _compute_recipe_hash(ns["gen"], {}, (), ())
    assert h1 == h2


class _Memoized:
    """A design input holding a field and a cached_property derived from it."""

    def __init__(self, rows):
        self.rows = rows

    @functools.cached_property
    def doubled(self):
        return 2 * self.rows


class _MemoOnly:
    """A design input whose only state, once read, is a memo."""

    @functools.cached_property
    def width(self):
        return 16


def test_reading_a_memo_keeps_a_designs_key():
    """A cached_property's memo, there only once read, is no part of the key.

    IRON's Operator._derived_under_bound and Copy's template are such memos;
    keyed, one design got two compile keys depending on whether anything had
    read them yet. The field the memo derives from still keys the design.
    """
    held = _Memoized(4)
    ns = {"__name__": "memo_mod", "held": held}
    exec("def gen(a, b, N=None):\n    return held.rows\n", ns)
    before = _compute_recipe_hash(ns["gen"], {}, (), ())
    assert held.doubled == 8 and "doubled" in vars(held)
    assert _compute_recipe_hash(ns["gen"], {}, (), ()) == before
    held.rows = 5
    assert _compute_recipe_hash(ns["gen"], {}, (), ()) != before
    # An instance holding nothing but a memo keys as one holding nothing.
    alone = _MemoOnly()
    ns = {"__name__": "memo_only_mod", "alone": alone}
    exec("def gen(a, b, N=None):\n    return alone.width\n", ns)
    before = _compute_recipe_hash(ns["gen"], {}, (), ())
    assert alone.width == 16 and "width" in vars(alone)
    assert _compute_recipe_hash(ns["gen"], {}, (), ()) == before


class _Owned:
    """A memo that refers back to the instance holding it."""

    def __init__(self, owner):
        self.owner = owner


class _Owner:
    """A design input whose memo, derived afresh, is a new object each time."""

    def __init__(self, rows):
        self.rows = rows

    @functools.cached_property
    def part(self):
        return _Owned(self)


def _memo_key(held):
    ns = {"__name__": "memo_read_mod", "held": held}
    exec("def gen(a, b, N=None):\n    return held.doubled\n", ns)
    return _compute_recipe_hash(ns["gen"], {}, (), ())


def test_an_assigned_or_stale_memo_keys_the_design():
    """A cached_property value that is not what its property derives is keyed.

    Two designs differing only by a value assigned under a cached_property's
    name, or by a memo read before its field changed, read different values,
    so they must not share a compile key. A memo equal to its derivation stays
    out, as test_reading_a_memo_keeps_a_designs_key requires.
    """
    small, large = _Memoized(4), _Memoized(4)
    small.doubled = 32
    large.doubled = 64
    assert _memo_key(small) != _memo_key(large)
    assert _memo_key(small) != _memo_key(_Memoized(4))
    stale, fresh = _Memoized(4), _Memoized(5)
    assert stale.doubled == 8
    stale.rows = 5
    assert stale.doubled == 8 and fresh.doubled == 10
    assert _memo_key(stale) != _memo_key(fresh)
    # A memo leading back to its owner is derived afresh as a new object
    # without walking around that cycle for ever.
    owner = _Owner(3)
    ns = {"__name__": "memo_owner_mod", "owner": owner}
    exec("def gen(a, b, N=None):\n    return owner.part.owner.rows\n", ns)
    before = _compute_recipe_hash(ns["gen"], {}, (), ())
    assert owner.part.owner is owner and "part" in vars(owner)
    assert _compute_recipe_hash(ns["gen"], {}, (), ()) == before


class _LazyMemo:
    """A memo whose value is a function from a module nothing else reaches."""

    def __init__(self, rows):
        self.rows = rows

    @functools.cached_property
    def helper(self):
        return importlib.import_module("lazy_helper").tile


def test_a_memo_left_out_adds_nothing_to_the_key(tmp_path):
    """Comparing a memo with its derivation leaves no trace in the key.

    The comparison describes both values, which can reach a module (here
    lazy_helper, through the function the memo holds) or code the design
    never reads otherwise. A memo left out as equal must not add that
    module's stamp or that code to the key.
    """
    (tmp_path / "lazy_helper.py").write_text("def tile():\n    return 1\n")
    sys.path.insert(0, str(tmp_path))
    try:
        lazy = _LazyMemo(2)
        ns = {"__name__": "memo_lazy_mod", "held": lazy}
        exec("def gen(a, b, N=None):\n    return held.rows\n", ns)
        before = _compute_recipe_hash(ns["gen"], {}, (), ())
        assert lazy.helper() == 1 and "helper" in vars(lazy)
        assert _compute_recipe_hash(ns["gen"], {}, (), ()) == before
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("lazy_helper", None)


def test_cache_key_covers_state_of_modules_reached_through_containers(tmp_path):
    """A module held in a container is more than its file stamp.

    With ``SOURCES = [scale_flags]`` and ``compile_flags=SOURCES[0].FLAGS``,
    the walk reaches the module as a container member; mutating its FLAGS in
    place (the file unchanged) must still move the key.
    """
    (tmp_path / "scale_flags.py").write_text("FLAGS = ['-DSTEP=1']\n")
    (tmp_path / "mod_design.py").write_text(
        "import numpy as np\n"
        "\n"
        "import scale_flags\n"
        "from aie.iron.kernel import ExternalFunction\n"
        "from aie.utils.compile.jit.markers import CompileTime, In, Out\n"
        "\n"
        "SOURCES = [scale_flags]\n"
        'SOURCE = "void k(int *a, int *b) {}"\n'
        "\n"
        "\n"
        "def k(a: In, b: Out, *, N: CompileTime[int]):\n"
        "    ty = np.ndarray[(N,), np.dtype[np.int32]]\n"
        "    return ExternalFunction(\n"
        '        "k",\n'
        '        object_file_name="k.o",\n'
        "        source_string=SOURCE,\n"
        "        arg_types=[ty, ty],\n"
        "        compile_flags=SOURCES[0].FLAGS,\n"
        "    )\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        import mod_design

        state = sys.modules["scale_flags"]

        def key():
            return CompilableDesign(
                mod_design.k, compile_kwargs={"N": 64}
            )._compute_cache_hash()

        before = key()
        assert key() == before, "the key must be stable while nothing changes"
        state.FLAGS.append("-O2")
        assert (
            key() != before
        ), "mutating a container-held module's state must move the key"
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("mod_design", None)
        sys.modules.pop("scale_flags", None)


def test_cache_key_survives_a_self_configuring_generator(tmp_path):
    """A generator that records what it learns keeps finding its own entry.

    A self-configuring design appends to a module-level list on every run
    -- the full-ELF learning path's instrumentation is exactly this -- and
    the walk keys that list, so every run moved the key: the entry a cold
    compile built was already stale for the next lookup, and the generator
    re-ran instead of the design being served from the cache. The
    mutations a run makes about its own inputs are now pinned while it
    runs (see ``_mask_generator_mutations``), so the next lookup computes
    the key its entry was built under -- while an edit made outside the
    run, the user changing kernel flags between compiles, still moves it.
    """
    (tmp_path / "learning_state.py").write_text(
        "LEARNED = []\n"
        "FLAGS = ['-DSTEP=1']\n"
        "\n"
        "\n"
        "def learned():\n"
        "    return LEARNED\n"
    )
    (tmp_path / "learning_design.py").write_text(
        "import learning_state\n"
        "import numpy as np\n"
        "\n"
        "from aie.iron.kernel import ExternalFunction\n"
        "from aie.utils.compile.jit.markers import CompileTime, In, Out\n"
        "\n"
        'SOURCE = "void learn(int *a, int *b) {}"\n'
        "\n"
        "\n"
        "def learn(a: In, b: Out, *, N: CompileTime[int]):\n"
        "    ty = np.ndarray[(N,), np.dtype[np.int32]]\n"
        "    learning_state.LEARNED.append(N)\n"
        "    return ExternalFunction(\n"
        '        "learn",\n'
        '        object_file_name="learn.o",\n'
        "        source_string=SOURCE,\n"
        "        arg_types=[ty, ty],\n"
        "        compile_flags=learning_state.FLAGS,\n"
        "    )\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        import learning_design

        state = sys.modules["learning_state"]

        def key():
            return CompilableDesign(
                learning_design.learn, compile_kwargs={"N": 64}
            )._compute_cache_hash()

        before = key()
        assert key() == before, "the key must be stable while nothing changes"

        # The generator's own run, under the watch the compile flow wraps
        # it in: it records what it learned about its own inputs.
        with _hash_mod._mask_generator_mutations(learning_design.learn, (64,)):
            state.LEARNED.append(64)
        assert key() == before, "the run's own record-keeping must not strand its entry"

        # A full-ELF cold compile runs the generator twice (infer, then
        # build); the second run happens under the same pins.
        with _hash_mod._mask_generator_mutations(learning_design.learn, (64,)):
            state.LEARNED.append(64)
        assert key() == before, "a second run learns under the same pins"

        # The user's edit between compiles is not the generator's doing.
        state.FLAGS.append("-O2")
        assert key() != before, "an edit outside the run still moves the key"
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("learning_design", None)
        sys.modules.pop("learning_state", None)


def test_mask_generator_mutations_never_swallows_a_failing_generator():
    """A generator that raises must surface its own error.

    The watch's cleanup originally left its finally block through bare
    return statements; a return inside finally discards the exception
    propagating out of the generator, the contextmanager then suppresses
    it, and _generate_uncached went on to read its result unassigned --
    CI saw UnboundLocalError in place of the user's error
    (iron_error_frames.py, taskgroup_carry.py). Every exit below must let
    the exception through, with the watch's record-keeping intact.
    """
    from aie.utils.compile.jit._hash import _MAX_KEY_DEPTH, _mask_generator_mutations

    def failing():
        raise ValueError("the design is broken")

    # No mutable object in the walk domain: the empty pre-snapshot exit.
    with pytest.raises(ValueError, match="the design is broken"):
        with _mask_generator_mutations(failing, ()):
            failing()

    # A domain whose container the generator does not touch: the
    # nothing-moved exit.
    with pytest.raises(ValueError, match="the design is broken"):
        with _mask_generator_mutations(failing, ([1, 2, 3],)):
            failing()

    # A domain the failing generator deepens past the walk's nesting bound:
    # the failed post-snapshot exit.
    deepened = [1]

    def deepening():
        nest = []
        for _ in range(_MAX_KEY_DEPTH + 2):
            nest = [nest]
        deepened.append(nest)
        raise ValueError("the design is broken")

    with pytest.raises(ValueError, match="the design is broken"):
        with _mask_generator_mutations(deepening, (deepened,)):
            deepening()

    # A domain the failing generator reconfigures: the mask records it AND
    # the exception still surfaces.
    learned = [1]

    def configuring():
        learned.append(2)
        raise ValueError("the design is broken")

    with pytest.raises(ValueError, match="the design is broken"):
        with _mask_generator_mutations(configuring, (learned,)):
            configuring()
    assert configuring.__iron_key_mask__


_CROSS_PROGRAM = """\
import sys

import numpy as np

from aie.iron.kernel import ExternalFunction
from aie.utils.compile.jit.markers import CompileTime, In, Out
from aie.utils.compile.jit.compilabledesign import CompilableDesign


def act(x):
    return x


FLAG_BY_OP = {act: '-DRELU', 'plain': '-DPLAIN'}
OPS = [act]

SOURCE = "void cross(int *a, int *b) {}"


def cross(a: In, b: Out, *, N: CompileTime[int]):
    ty = np.ndarray[(N,), np.dtype[np.int32]]
    return ExternalFunction(
        "cross",
        object_file_name="cross.o",
        source_string=SOURCE,
        arg_types=[ty, ty],
        compile_flags=(act, FLAG_BY_OP, OPS),
    )


print(CompilableDesign(cross, compile_kwargs={'N': 64})._compute_cache_hash())
"""


@pytest.mark.parametrize("seed", ["0", "1", "2"])
def test_cache_key_is_the_same_in_every_process(seed):
    """Key a file-less design with function keys and aliased helpers identically everywhere.

    ``repr(key)`` once put a function's address into the record, so every
    process computed a different key for ``{act: '-DRELU'}`` and the cache
    never hit. An aliased file-less helper was recorded only at whichever
    of its positions the walk reached first, and that order follows
    set iteration, which PYTHONHASHSEED varies per process -- a notebook
    restart missed. Keys are now address- and order-free, so every seed
    (and every process) agrees.
    """

    def key_under(hashseed):
        result = subprocess.run(
            [sys.executable, "-c", _CROSS_PROGRAM],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": hashseed},
            timeout=60,
        )
        assert result.stdout.strip(), result.stderr
        return result.stdout.strip()

    assert key_under(seed) == key_under("0")


def test_cache_key_does_not_generate_the_design():
    def scale(a: In, *, N: CompileTime[int]):
        raise AssertionError("the key generated the design")

    CompilableDesign(scale, compile_kwargs={"N": 64})._compute_cache_hash()


def test_unnamed_fifos_are_named_per_program(scale_design, npu2_device):
    """The same design generates the same names however many came before it."""
    _, gen = scale_design
    first, second = (
        CompilableDesign(gen, compile_kwargs={"N": 64})._generated.mlir_text
        for _ in range(2)
    )
    assert first == second
    assert "aie.objectfifo @of_in(" in first and "aie.objectfifo @of_out(" in first


def test_hash_differs_for_different_kwargs_value():
    gen = _gemm_gen()
    d1 = CompilableDesign(gen, compile_kwargs={"M": 512})
    d2 = CompilableDesign(gen, compile_kwargs={"M": 1024})
    assert hash(d1) != hash(d2)


def test_hash_differs_for_different_kwargs_key():
    gen = _gemm_gen()
    d1 = CompilableDesign(gen, compile_kwargs={"M": 512})
    d2 = CompilableDesign(gen, compile_kwargs={"K": 512})
    assert hash(d1) != hash(d2)


def test_hash_stable_regardless_of_kwargs_dict_insertion_order():
    """JSON dump is sorted, so insertion order must not matter."""
    gen = _gemm_gen()
    d1 = CompilableDesign(gen, compile_kwargs={"M": 512, "K": 256})
    d2 = CompilableDesign(gen, compile_kwargs={"K": 256, "M": 512})
    assert hash(d1) == hash(d2)


def test_hash_differs_for_different_aiecc_flags():
    gen = _gemm_gen()
    d1 = CompilableDesign(gen, aiecc_flags=[])
    d2 = CompilableDesign(gen, aiecc_flags=["--verbose"])
    assert hash(d1) != hash(d2)


def test_hash_differs_for_different_compile_flags():
    gen = _gemm_gen()
    d1 = CompilableDesign(gen, compile_flags=[])
    d2 = CompilableDesign(gen, compile_flags=["-O3"])
    assert hash(d1) != hash(d2)


def test_hash_differs_for_different_include_paths():
    """-I directories change which headers the C++ kernel compiles against."""
    gen = _gemm_gen()
    d1 = CompilableDesign(gen, include_paths=["/a/include"])
    d2 = CompilableDesign(gen, include_paths=["/b/include"])
    assert hash(d1) != hash(d2)


def test_hash_differs_for_include_path_order():
    """-I search order decides which header wins, so it is not order-free."""
    gen = _gemm_gen()
    d1 = CompilableDesign(gen, include_paths=["/a/include", "/b/include"])
    d2 = CompilableDesign(gen, include_paths=["/b/include", "/a/include"])
    assert hash(d1) != hash(d2)


def test_hash_differs_for_different_generators():
    # Use meaningfully different bodies so that co_code differs.
    def gen_a(*, M: CompileTime[int]):
        x = M + 1  # noqa: F841
        return x

    def gen_b(*, M: CompileTime[int]):
        x = M * 2  # noqa: F841
        return x

    d1 = CompilableDesign(gen_a, compile_kwargs={"M": 512})
    d2 = CompilableDesign(gen_b, compile_kwargs={"M": 512})
    assert hash(d1) != hash(d2)


def test_hash_works_without_a_peano_compiler(tmp_path):
    """``hash(design)`` must not require Peano to be installed.

    The CI "Build and Test (Release, ...)" matrix doesn't install Peano,
    yet pytest still imports CompilableDesign and hashes designs as part
    of its membership / equality checks.  ``_compute_hash`` must fall back
    to the "absent" sentinel rather than letting the ``RuntimeError`` raised
    by ``peano_cxx_path`` escape. A Peano directory with no compiler in it
    stands in for the missing install.
    """
    hashes = _in_process(
        """
        from aie.utils import config
        from aie.utils.compile.jit.compilabledesign import CompilableDesign
        from test_compilabledesign import _gemm_gen

        try:
            config.peano_cxx_path()
        except RuntimeError as e:
            assert "Peano compiler not found" in str(e), e
        else:
            raise AssertionError("Peano's compiler was found")
        gen = _gemm_gen()
        print(json.dumps([
            hash(CompilableDesign(gen, compile_kwargs={"M": m}))
            for m in (512, 512, 1024)
        ]))
        """,
        PEANO_INSTALL_DIR=str(tmp_path),
    )

    # Equal-keyed designs must still match, different-keyed designs differ.
    assert hashes[0] == hashes[1] != hashes[2]


def test_dispatch_defaults_do_not_change_recipe():
    def make(default):
        def gen(*, count: DispatchTime[np.int32] = default):
            pass

        return CompilableDesign(gen)

    first, second = make(3), make(7)
    assert first.recipe_hash == second.recipe_hash
    assert first.split_runtime_args((), {}) == ([], {"count": 3})
    assert second.split_runtime_args((), {}) == ([], {"count": 7})
    assert (
        first.specialize(count=5).recipe_hash == second.specialize(count=5).recipe_hash
    )
    assert first.recipe_hash != first.specialize(count=5).recipe_hash


def test_compile_defaults_change_recipe_unless_explicitly_bound():
    def make(default):
        def gen(*, count: CompileTime[int] = default):
            pass

        return CompilableDesign(gen)

    first, second = make(3), make(7)
    assert first.recipe_hash != second.recipe_hash
    assert (
        first.specialize(count=5).recipe_hash == second.specialize(count=5).recipe_hash
    )


@pytest.mark.parametrize(
    "annotation",
    [DispatchTime[np.int32], DispatchTime[np.int64], CompileTime[np.int32], In, Out],
)
def test_recipe_uses_resolved_annotations(annotation):
    def gen(*, count):
        pass

    def make(ann):
        from types import FunctionType

        clone = FunctionType(gen.__code__, {**gen.__globals__, "alias": annotation})
        clone.__annotations__ = {"count": ann}
        return CompilableDesign(clone)

    assert make(annotation).recipe_hash == make("alias").recipe_hash
    if annotation != DispatchTime[np.int32]:
        assert make(annotation).recipe_hash != make(DispatchTime[np.int32]).recipe_hash


def test_hash_differs_for_compile_time_change_with_dispatch_param_present():
    """Contrast case.

    CompileTime[T] changes still rehash even when the same generator also
    declares a DispatchTime[T] param.
    """
    gen = _dispatch_gen()
    d1 = CompilableDesign(gen, compile_kwargs={"N": 512})
    d2 = CompilableDesign(gen, compile_kwargs={"N": 1024})
    assert hash(d1) != hash(d2)


def test_dispatch_time_explicit_specialization_enters_hash():
    gen = _dispatch_gen()
    dynamic = CompilableDesign(gen, compile_kwargs={"N": 512})
    static = dynamic.specialize(scale=np.int32(4))
    assert static.dispatch_params == []
    assert static.dispatch_param_types == []
    assert static.compile_params == ["N", "scale"]
    assert type(static.compile_kwargs["scale"]) is int
    assert hash(static) != hash(dynamic)
    assert hash(static) != hash(static.specialize(scale=5))
    assert dynamic.dispatch_params == ["scale"]
    restored = CompilableDesign.from_json(static.to_json(), gen)
    assert restored.compile_kwargs == static.compile_kwargs
    assert restored.dispatch_params == []


@pytest.mark.parametrize("value", [1.0, 1.5, "4", None, True, np.bool_(False)])
def test_dispatch_specialization_rejects_nonintegers(value):
    with pytest.raises(TypeError, match="integer"):
        CompilableDesign(_dispatch_gen()).specialize(scale=value)


@pytest.mark.parametrize("value", [-(2**31) - 1, 2**31])
def test_dispatch_specialization_rejects_overflow(value):
    with pytest.raises(ValueError, match="out of range"):
        CompilableDesign(_dispatch_gen()).specialize(scale=value)


def test_dispatch_specialization_keyword_only_binding():
    def gen(
        a: In,
        *,
        first: DispatchTime[np.int32],
        second: DispatchTime[np.int32],
        last: DispatchTime[np.int32] = 7,
    ):
        pass

    design = CompilableDesign(gen).specialize(first=4)
    assert design.split_runtime_args(("tensor",), {"second": 6}) == (
        ["tensor"],
        {"second": 6, "last": 7},
    )
    assert design.split_runtime_args(("tensor",), {"second": 6, "last": 9}) == (
        ["tensor"],
        {"last": 9, "second": 6},
    )
    with pytest.raises(TypeError, match="specialized"):
        design.split_runtime_args(("tensor",), {"second": 6, "first": 5})
    with pytest.raises(TypeError, match="Multiple values"):
        design.split_runtime_args(("tensor",), {"a": "another tensor"})
    with pytest.raises(TypeError, match="too many positional"):
        design.split_runtime_args(("tensor", 6), {})


def test_tensor_type_binds_and_keys_the_design():
    observed = []

    def gen(a: In):
        observed.append(a)

    small = np.ndarray[(16, 32), np.dtype[np.int16]]
    large = np.ndarray[(32, 32), np.dtype[np.int16]]
    design = CompilableDesign(gen).specialize(a=small)
    design.generate_mlir()
    (a,) = observed
    assert isinstance(a, In) and a.name == "a"
    assert (a.shape, a.dtype, a.ndarray_type) == ((16, 32), np.int16, small)
    assert design.split_runtime_args(("tensor",), {}) == (["tensor"], {})
    assert (
        design._compute_cache_hash()
        == CompilableDesign(gen, compile_kwargs={"a": small})._compute_cache_hash()
        == CompilableDesign(gen).specialize(a=a)._compute_cache_hash()
    )
    assert (
        design._compute_cache_hash() != design.specialize(a=large)._compute_cache_hash()
    )
    assert design._compute_cache_hash() != CompilableDesign(gen)._compute_cache_hash()


def test_unbound_tensor_parameter_names_specialize():
    def gen(a: In):
        a.shape

    with pytest.raises(RuntimeError, match=r"specialize\(a=np.ndarray"):
        CompilableDesign(gen).generate_mlir()


def test_dispatch_keyword_only_specialization_generates_constant():
    observed = []

    def gen(a: In, *, count: DispatchTime[np.int32]):
        observed.append(count)

    design = CompilableDesign(gen).specialize(count=4)
    design.generate_mlir()
    assert observed == [4]
    assert design.split_runtime_args(("tensor",), {}) == (["tensor"], {})


def test_hash_works_when_dispatch_toolchain_is_missing(tmp_path):
    """``hash(design)`` must not require the dispatch toolchain to be installed.

    A host C++ compiler is needed to *compile* a DispatchTime[T] design, but
    hashing it must still work without one.
    """
    hashes = _in_process(
        """
        from aie.utils import config
        from aie.utils.compile.jit.compilabledesign import CompilableDesign
        from test_compilabledesign import _dispatch_gen

        try:
            config.host_cxx_path()
        except RuntimeError as e:
            assert "CXX is set" in str(e), e
        else:
            raise AssertionError("a host compiler was found")
        gen = _dispatch_gen()
        print(json.dumps([
            hash(CompilableDesign(gen, compile_kwargs={"N": 512})) for _ in range(2)
        ]))
        """,
        CXX=str(tmp_path / "missing-c++"),
    )
    assert hashes[0] == hashes[1]


_ARTIFACT_HASH = """
from pathlib import Path
from aie.utils import config
from aie.utils.compile.jit._hash import _compute_artifact_hash
from test_compilabledesign import _gemm_gen

generator = {generator}
dynamic = {dynamic}
"""


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("generator_kind", ["callable", "path"])
@pytest.mark.parametrize("tool", ["aiecc", "peano_cxx", "host_cxx"])
@pytest.mark.parametrize("change", ["mtime", "size", "path"])
def test_artifact_hash_tracks_active_compilers(
    tmp_path, dynamic, generator_kind, tool, change
):
    exe = ".exe" if os.name == "nt" else ""
    name = {"aiecc": "aiecc", "peano_cxx": "clang++", "host_cxx": "c++"}[tool]
    resolve = {
        "aiecc": "aiecc_path",
        "peano_cxx": "peano_cxx_path",
        "host_cxx": "host_cxx_path",
    }[tool]
    if generator_kind == "callable":
        generator = "_gemm_gen()"
    else:
        (tmp_path / "design.mlir").write_text("module {}")
        generator = f"Path({str(tmp_path / 'design.mlir')!r})"

    def hash_with(compiler):
        # The compiler is found as compilation finds it: aiecc and the host
        # compiler through their variables, Peano's through its install.
        variable, value = {
            "aiecc": ("AIECC_PATH", str(compiler)),
            "host_cxx": ("CXX", str(compiler)),
            "peano_cxx": ("PEANO_INSTALL_DIR", str(compiler.parents[1])),
        }[tool]
        return _in_process(
            _ARTIFACT_HASH.format(generator=generator, dynamic=dynamic)
            + f"assert config.{resolve}() == {str(compiler)!r}\n"
            + "print(json.dumps(_compute_artifact_hash(generator, [], [], True, dynamic)))\n",
            **{variable: value},
        )

    compiler = tmp_path / "first" / "bin" / f"{name}{exe}"
    compiler.parent.mkdir(parents=True)
    compiler.write_text("compiler")
    compiler.chmod(0o755)
    before = hash_with(compiler)
    stat = compiler.stat()
    if change == "mtime":
        # NTFS timestamps have 100 ns resolution.
        os.utime(compiler, ns=(stat.st_atime_ns, stat.st_mtime_ns + 100))
    elif change == "size":
        compiler.write_text("different compiler")
        os.utime(compiler, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    else:
        replacement = tmp_path / "other" / "bin" / compiler.name
        replacement.parent.mkdir(parents=True)
        replacement.write_bytes(compiler.read_bytes())
        replacement.chmod(0o755)
        os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        compiler = replacement
    after = hash_with(compiler)

    assert (before != after) == (
        tool != "host_cxx" or (dynamic and generator_kind == "callable")
    )


def test_artifact_hash_names_the_kernel_source_tree():
    # A before/after run compiles one design against two kernel trees; the
    # factories read the tree only once the generator runs.
    script = _ARTIFACT_HASH.format(generator="_gemm_gen()", dynamic=False) + (
        "print(json.dumps(_compute_artifact_hash(generator, [], [], True)))\n"
    )
    hashes = {
        _in_process(script, MLIR_AIE_KERNEL_SOURCES=tree)
        for tree in (None, "/trees/base", "/trees/change")
    }
    assert len(hashes) == 3


def test_artifact_hash_reads_the_kernel_source_tree(tmp_path):
    # A candidate edited in place under one tree must not reuse its old build.
    script = _ARTIFACT_HASH.format(generator="_gemm_gen()", dynamic=False) + (
        "print(json.dumps(_compute_artifact_hash(generator, [], [], True)))\n"
    )
    source = tmp_path / "aie_kernels" / "k.cc"
    source.parent.mkdir()
    source.write_text("int k;")
    before = _in_process(script, MLIR_AIE_KERNEL_SOURCES=str(tmp_path))
    source.write_text("int k2;")
    assert _in_process(script, MLIR_AIE_KERNEL_SOURCES=str(tmp_path)) != before


def test_hash_for_path_generator_uses_path_string():
    d1 = CompilableDesign(Path("/a/design.mlir"))
    d2 = CompilableDesign(Path("/b/design.mlir"))
    assert hash(d1) != hash(d2)


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("current_outputs", [False, True])
def test_explicit_outputs_discard_objects_when_cache_disabled(
    tmp_path, use_cache, current_outputs
):
    from aie.utils.compile.jit import _manifest

    kernel_dir = tmp_path / "work"
    kernel_dir.mkdir()
    obj = kernel_dir / "kernel.o"
    obj.write_bytes(b"previous compilation")
    output = tmp_path / "design.xclbin"
    output.write_bytes(b"previous output")
    _manifest.record(kernel_dir, [], [])
    if current_outputs:
        _manifest.record_outputs(kernel_dir, "build-key", [output])
    assert _manifest.is_valid(kernel_dir)

    design = CompilableDesign(_gemm_gen()).specialize(use_cache=use_cache)
    reused = design._reuse_explicit_outputs(
        kernel_dir, "build-key", {"xclbin": output}, shared=False
    )

    assert reused == (use_cache and current_outputs)
    assert obj.exists() == use_cache


def test_hash_for_existing_source_file_tracks_content(tmp_path):
    """Changing a source file's content must change the hash.

    The key digests bytes, so an edit is observable without waiting out
    filesystem mtime granularity.
    """
    src = tmp_path / "kernel.cc"
    src.write_text("// v1")
    d1 = CompilableDesign(_gemm_gen(), source_files=[src])
    h1 = hash(d1)

    src.write_text("// v2")

    d2 = CompilableDesign(_gemm_gen(), source_files=[src])
    assert h1 != hash(d2)


def test_hash_survives_touch_of_an_unchanged_source(tmp_path):
    """Restamping a source file must NOT change the hash.

    This is the property that makes the cache reusable at all across a fresh
    checkout, a reinstall or a ``cp``: those restamp every file without
    changing a byte, and under an mtime-keyed hash every entry was invalidated
    for reasons that had nothing to do with the build.
    """
    src = tmp_path / "kernel.cc"
    src.write_text("// v1")
    d1 = CompilableDesign(_gemm_gen(), source_files=[src])
    h1 = hash(d1)

    st = src.stat()
    os.utime(src, (st.st_atime + 10_000, st.st_mtime + 10_000))

    d2 = CompilableDesign(_gemm_gen(), source_files=[src])
    assert hash(d2) == h1


def test_hash_survives_touch_of_an_unchanged_object_file(tmp_path):
    """Same property for prebuilt objects, which are keyed the same way."""
    obj = tmp_path / "kernel.o"
    obj.write_bytes(b"\x7fELF-not-really")
    d1 = CompilableDesign(_gemm_gen(), object_files=[obj])
    h1 = hash(d1)

    st = obj.stat()
    os.utime(obj, (st.st_atime + 10_000, st.st_mtime + 10_000))

    d2 = CompilableDesign(_gemm_gen(), object_files=[obj])
    assert hash(d2) == h1


def test_hash_for_path_generator_survives_touch_but_tracks_content(tmp_path):
    """A static .mlir design is keyed the same way as a C++ source."""
    design = tmp_path / "design.mlir"
    design.write_text("module {}\n")
    h1 = hash(CompilableDesign(design))

    st = design.stat()
    os.utime(design, (st.st_atime + 10_000, st.st_mtime + 10_000))
    assert hash(CompilableDesign(design)) == h1

    design.write_text("module { // edited\n}\n")
    assert hash(CompilableDesign(design)) != h1


def test_hash_changes_when_content_changes_under_a_preserved_mtime(tmp_path):
    """Two different kernels at one path with one mtime must not share a key.

    This is the correctness half rather than the hit-rate half.  An mtime-keyed
    hash cannot tell these apart, so the second build is served the first
    build's artifact -- a stale-artifact ride, where a changed kernel runs as
    the old binary.  Restoring the mtime is not exotic: ``git checkout`` of
    another revision, a restore from an archive that carries timestamps, and
    any build step that copies with ``-p`` all reproduce it.
    """
    src = tmp_path / "kernel.cc"
    src.write_text("void k() { /* v1 */ }")
    st = src.stat()
    h1 = hash(CompilableDesign(_gemm_gen(), source_files=[src]))

    src.write_text("void k() { /* v2 -- different code */ }")
    os.utime(src, (st.st_atime, st.st_mtime))  # same timestamp, new bytes
    assert src.stat().st_mtime == st.st_mtime

    assert hash(CompilableDesign(_gemm_gen(), source_files=[src])) != h1


def test_hash_keys_on_the_aiecc_the_compile_uses(tmp_path):
    """aiecc must be resolved as compilation resolves it, not via PATH."""
    script = """
        from aie.utils.compile.jit.compilabledesign import CompilableDesign
        from test_compilabledesign import _gemm_gen

        print(json.dumps(CompilableDesign(_gemm_gen())._compute_cache_hash()))
        """
    hashes = []
    for build in ("first", "second"):
        aiecc = tmp_path / build
        aiecc.write_text(build)
        hashes.append(_in_process(script, AIECC_PATH=str(aiecc)))
    assert hashes[0] != hashes[1]


def test_content_digest_streams_a_large_file(tmp_path):
    """Digesting must not materialise the whole input.

    In-tree kernels already carry multi-megabyte generated LUT headers, so the
    read is chunked; this pins that the chunked path agrees with hashlib.
    """
    import hashlib

    blob = tmp_path / "big.h"
    payload = (b"0123456789abcdef" * 64) * 1024 + b"tail"  # 1 MiB + 4, two reads
    blob.write_bytes(payload)

    assert _hash_mod._content_digest(blob) == hashlib.sha256(payload).hexdigest()


def test_unreadable_input_does_not_alias_onto_a_readable_one(tmp_path):
    """An input we cannot read must not share a key with one we can.

    Skipping it would collapse "missing" and "empty" onto the same digest, so a
    design whose kernel disappeared would hit the entry built when it was there.
    """
    missing = tmp_path / "gone.cc"
    empty = tmp_path / "empty.cc"
    empty.write_bytes(b"")

    absent = _hash_mod._content_digest(missing)
    assert absent.startswith("<unreadable:")
    assert absent != _hash_mod._content_digest(empty)


def _design(body, name="design", module="designs.probe"):
    """A generator built from source, so a pair can differ in exactly one way."""
    ns = {"__name__": module}
    exec(body, ns)  # noqa: S102 -- controlling the source is the point
    return ns[name]


@pytest.mark.parametrize(
    "signature", ["a, b", "a: In, *, count: DispatchTime[np.int32] = 3"]
)
def test_hash_is_stable_for_a_generator_with_a_nested_function(tmp_path, signature):
    """repr() of a nested code object embeds its address; the key must not."""
    script = tmp_path / "probe.py"
    script.write_text(
        "from aie.utils.compile.jit._hash import _compute_recipe_hash\n"
        "from aie.iron import DispatchTime, In\n"
        "import numpy as np\n"
        "def make():\n"
        f"    def design({signature}):\n"
        "        def core(x):\n"
        "            return x + 1\n"
        "        return core\n"
        "    return design\n"
        "print(_compute_recipe_hash(make(), {}, (), ()))\n"
    )
    seen = {
        subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, check=True
        ).stdout.strip()
        for _ in range(3)
    }
    assert len(seen) == 1, f"recipe hash differed between processes: {seen}"


def test_hash_distinguishes_designs_differing_only_in_a_nested_body():
    """Only recursion into the nested code object can tell these apart.

    Both are named `design` in one module, so qualname and module cannot
    discriminate, and the outer bytecode is asserted byte-identical.
    """

    def build(leaf):
        return _design(
            "def design(a, b):\n"
            "    def core(x):\n"
            f"        return x + {leaf}\n"
            "    return core\n"
        )

    a, b = build(1), build(2)
    assert a.__qualname__ == b.__qualname__
    assert (
        a.__code__.co_code == b.__code__.co_code
    ), "outer bytecode differs; this test would not exercise the nested walk"
    assert _compute_hash(a, {}, [], [], [], []) != _compute_hash(b, {}, [], [], [], [])


def test_hash_distinguishes_designs_calling_different_symbols():
    """A symbol is an index into co_names, so the bytecode is identical."""

    def build(kernel):
        return _design(
            "def design(a_ty, b_ty, c_ty):\n"
            "    def core_body(a, b, c):\n"
            f"        {kernel}(a, b, c)\n"
            "    return core_body\n"
        )

    a, b = build("matmul_bf16"), build("matmul_i8")
    nested_a, nested_b = (
        next(c for c in fn.__code__.co_consts if isinstance(c, CodeType))
        for fn in (a, b)
    )
    assert (
        nested_a.co_code == nested_b.co_code
    ), "nested bytecode differs; this test would not exercise co_names"
    assert _compute_hash(a, {}, [], [], [], []) != _compute_hash(b, {}, [], [], [], [])


def test_hash_distinguishes_designs_differing_only_in_a_compile_time_default():
    """A CompileTime[T] left at its default never reaches compile_kwargs."""

    def build(tile):
        return _design(
            f"def design(a, b, *, TILE=({tile})):\n"
            "    def core(x):\n"
            "        return x * TILE\n"
            "    return core\n"
        )

    a, b = build(512), build(1024)
    assert (
        a.__code__.co_code == b.__code__.co_code
    ), "bytecode differs; the default would not be the only difference"
    assert _compute_hash(a, {}, [], [], [], []) != _compute_hash(b, {}, [], [], [], [])


def test_hash_of_a_callable_compile_time_value_is_stable_and_not_blind():
    """The callable branch of _kwarg_repr needs the same treatment."""

    def build(factor):
        return _design(
            "def act(x):\n"
            "    def inner(y):\n"
            f"        return y * {factor}\n"
            "    return inner(x)\n",
            name="act",
        )

    gen = _design("def design(a, b):\n    return a\n")

    def key(act):
        return _compute_hash(gen, {"act": act}, [], [], [], [])

    assert key(build(2)) == key(build(2))
    assert key(build(2)) != key(build(3))


def test_hash_of_a_callable_compile_time_value_follows_its_callees():
    """A callable compile-time value's helpers are followed like the generator's.

    ``act`` calls ``helper`` from its own module; only recursion into the
    callee's body (not just ``act``'s own bytecode, which only names
    ``helper``) can tell the two builds apart.
    """

    def build(leaf):
        return _design(
            f"def helper(x):\n"
            f"    return x + {leaf}\n"
            "def act(x):\n"
            "    return helper(x)\n",
            name="act",
        )

    gen = _design("def design(a, b):\n    return a\n")

    def key(act):
        return _compute_hash(gen, {"act": act}, [], [], [], [])

    assert key(build(1)) == key(build(1))
    assert key(build(1)) != key(build(2))


def test_hash_follows_a_generators_closure():
    """A closure reaches its helper and constants through cells, not globals.

    Both generators have identical bytecode and globals; only the captured
    helper's body, or the captured constant, tells them apart.
    """

    def build(leaf, scale):
        return _design(
            "def make():\n"
            "    def helper(x):\n"
            f"        return x + {leaf}\n"
            f"    scale = {scale}\n"
            "    def design(a, b):\n"
            "        return helper(a) * scale\n"
            "    return design\n",
            name="make",
        )()

    def key(fn):
        return _compute_hash(fn, {}, [], [], [], [])

    a, b, c = build(1, 2), build(2, 2), build(1, 3)
    assert a.__code__.co_code == b.__code__.co_code == c.__code__.co_code
    assert key(a) == key(build(1, 2))
    assert key(a) != key(b)
    assert key(a) != key(c)


def _add_value(flag):
    return ExternalFunction(
        "add_value",
        source_string="void add_value() {}",
        arg_types=[],
        compile_flags=[f"-DADD_VALUE={flag}"],
    )


def _via_global(flag):
    ns = {"__name__": "designs.probe", "kernel": _add_value(flag)}
    exec("def design(a, b):\n    return kernel(a, b)\n", ns)  # noqa: S102
    return ns["design"]


def _via_closure(flag):
    kernel = _add_value(flag)

    def design(a, b):
        return kernel(a, b)

    return design


@pytest.mark.parametrize("build", [_via_global, _via_closure])
def test_hash_follows_an_external_function_the_generator_reaches(build):
    """A kernel's compile flags change neither the bytecode nor its sources."""

    def key(fn):
        return _compute_hash(fn, {}, [], [], [], [])

    a, b = build(5), build(10)
    assert a.__code__.co_code == b.__code__.co_code
    assert key(a) == key(build(5))
    assert key(a) != key(b)


def test_hash_survives_a_move_of_the_design_file():
    """co_filename and line info are not part of the design."""
    src = "def design(a):\n    def core(x):\n        return x + 1\n    return core\n"

    def build(filename, line_offset=0):
        ns = {"__name__": "designs.probe"}
        exec(  # noqa: S102 -- the location is what this test varies
            compile("\n" * line_offset + src, filename, "exec"), ns
        )
        return ns["design"]

    def key(fn):
        return _compute_hash(fn, {}, [], [], [], [])

    assert key(build("/checkout-a/design.py")) == key(build("/checkout-b/design.py"))
    assert key(build("/checkout-a/design.py")) == key(
        build("/checkout-a/design.py", line_offset=8)
    )
    # Reflowing a body leaves co_code alone and rewrites co_linetable, which a
    # uniform line shift does not.
    flat = _design("def design(a):\n    return (a + 1)\n")
    reflowed = _design("def design(a):\n    return (\n        a\n        + 1\n    )\n")
    assert flat.__code__.co_code == reflowed.__code__.co_code
    assert key(flat) == key(reflowed)


def _nest(leaf, depth=40):
    src = f"def f0():\n    {leaf}\n"
    for i in range(1, depth):
        body = "\n".join("    " + line for line in src.splitlines())
        src = f"def f{i}():\n{body}\n    return f{i - 1}\n"
    return _design(src, name=f"f{depth - 1}")


def test_hash_distinguishes_bodies_nested_past_any_fixed_depth():
    """A bound on the walk would silently collide designs differing past it."""
    assert _compute_hash(_nest("return 1"), {}, [], [], [], []) != _compute_hash(
        _nest("return 2"), {}, [], [], [], []
    )


def test_hash_handles_deeply_nested_functions():
    """The walk must terminate on pathological nesting."""
    assert len(_compute_hash(_nest("pass"), {}, [], [], [], [])) == 24


def test_hash_follows_the_helpers_a_generator_calls():
    """The generator's bytecode names a helper; the helper's body is elsewhere."""

    def build(leaf, limit=4):
        return _design(
            f"LIMIT = {limit}\n"
            "def helper(x):\n"
            f"    return min(x + {leaf}, LIMIT)\n"
            "def design(a):\n"
            "    return helper(a)\n"
        )

    def key(fn):
        return _compute_hash(fn, {}, [], [], [], [])

    assert key(build(1)) == key(build(1))
    assert key(build(1)) != key(build(2))
    assert key(build(1)) != key(build(1, limit=8))


def test_hash_follows_fileless_helpers_but_not_installed_packages():
    """Code with no file is followed by its code; an installed package is not followed."""

    def key(module, leaf):
        gen = _design("def design(a):\n    return helper(a)\n")
        helper = f"def helper(x):\n    return x + {leaf}\n"
        gen.__globals__["helper"] = _design(helper, "helper", module)
        return _compute_hash(gen, {}, [], [], [], [])

    assert key("designs.util", 1) != key("designs.util", 2)
    assert key("numpy", 1) == key("numpy", 2)


def test_the_kernel_harness_key_covers_its_helper_modules():
    """kernel_design's one generator builds every kernel test through helpers.

    An edit to one used to keep the key, so a design cached before the edit
    ran in place of the edited one.
    """
    reached = _hash_mod._python_identity([kd._stream.compilable.mlir_generator])
    for module in (kd, _pipeline):
        assert f"{module.__name__}@".encode() in reached


def test_the_key_reaches_the_builtins_module():
    """`builtins` is a module with no `__file__` attribute at all."""

    def generator(x):
        if not x:
            raise builtins.AssertionError("x")

    assert _hash_mod._python_identity([generator]) == _hash_mod._python_identity(
        [generator]
    )


def test_the_key_of_a_generator_with_a_rewritten_assert():
    """pytest rewrites `assert` to reach `AssertionError` through `builtins`."""

    def generator(x):
        assert x, "x"
        raise ValueError("y")

    assert _hash_mod._python_identity([generator]) == _hash_mod._python_identity(
        [generator]
    )


def test_the_kernel_harness_key_is_the_same_in_every_process(tmp_path):
    """Neither the hash seed nor what else the process imported moves the key.

    Importing a submodule binds it on its package, which the key reaches.
    """
    script = tmp_path / "probe.py"
    script.write_text(
        "import sys\n"
        "for name in sys.argv[1:]:\n"
        "    __import__(name)\n"
        "from aie.iron.algorithms import kernel_design as kd\n"
        "from aie.utils.compile.jit._hash import _compute_recipe_hash\n"
        "print(_compute_recipe_hash(kd._stream.compilable.mlir_generator, {}, (), ()))\n"
    )
    seen = {
        subprocess.run(
            [sys.executable, str(script), *imports],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).stdout.strip()
        for seed, imports in (("1", ()), ("2", ("aie.utils.hostruntime.cli",)))
    }
    assert seen == {
        _compute_recipe_hash(kd._stream.compilable.mlir_generator, {}, (), ())
    }


def test_a_design_run_as_a_script_keys_as_its_import(tmp_path):
    """Running a design's file, by path or with -m, keys it as importing it does.

    The file is keyed by its bytes: rewriting them with a later mtime is a
    hit, an edit a miss.
    """
    (tmp_path / "scaled.py").write_text(
        "from aie.iron.device import NPU2Col1\n"
        "from aie.utils.compile.jit._hash import _compute_recipe_hash\n"
        "FACTOR = 3\n\n\n"
        "def scale(x):\n"
        "    return x * FACTOR\n\n\n"
        "def design(a, b):\n"
        "    return scale(a), NPU2Col1()\n\n\n"
        "def key():\n"
        "    return _compute_recipe_hash(design, {}, (), ())\n\n\n"
        "if __name__ == '__main__':\n"
        "    device = NPU2Col1()\n"
        "    print(key())\n"
    )
    (tmp_path / "importer.py").write_text("import scaled\n\nprint(scaled.key())\n")

    def key(*args):
        return subprocess.run(
            [sys.executable, *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    imported = key("importer.py")
    assert key("scaled.py") == imported
    assert key("-m", "scaled") == imported
    scaled = tmp_path / "scaled.py"
    stat = scaled.stat()
    scaled.write_text(scaled.read_text())
    os.utime(scaled, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**10))
    assert key("scaled.py") == key("importer.py") == imported
    (tmp_path / "scaled.py").write_text(
        (tmp_path / "scaled.py").read_text().replace("FACTOR = 3", "FACTOR = 4")
    )
    assert key("scaled.py") == key("importer.py") != imported


_LAZY_FILES = {
    "lazy_impl": "class Impl:\n    pass\n",
    "lazy_holder": (
        "_instance = None\n\n\n"
        "def load():\n"
        "    global _instance\n"
        "    from lazy_impl import Impl\n\n"
        "    _instance = Impl()\n"
    ),
    "lazy_design": (
        "import lazy_holder\n"
        "from aie.utils.compile.jit.markers import CompileTime\n\n\n"
        "def design(*, N: CompileTime[int]):\n"
        "    lazy_holder.load()\n"
    ),
}


def test_the_key_does_not_follow_an_instance_bound_after_import(tmp_path):
    """A global bound lazily, as aie.utils binds its default NPU runtime, is state.

    Following it made the key depend on whether the process had loaded the
    runtime before the key first reached the module.
    """
    for name, text in _LAZY_FILES.items():
        (tmp_path / f"{name}.py").write_text(text)
    sys.path.insert(0, str(tmp_path))

    def key(load):
        for name in _LAZY_FILES:
            sys.modules.pop(name, None)
        gen = importlib.import_module("lazy_design").design
        if load:
            sys.modules["lazy_holder"].load()
        return _compute_recipe_hash(gen, {"N": 1}, (), ())

    try:
        assert key(load=True) == key(load=False)
    finally:
        sys.path.remove(str(tmp_path))
        for name in _LAZY_FILES:
            sys.modules.pop(name, None)


_SETTINGS_FILES = {
    "eager_settings": "class Settings:\n    depth = 2\n\n\nSETTINGS = Settings()\n",
    "eager_helper": (
        "from eager_settings import SETTINGS\n\n\n"
        "def depth():\n"
        "    return SETTINGS.depth\n"
    ),
    "eager_design": (
        "from eager_helper import depth\n"
        "from aie.utils.compile.jit.markers import CompileTime\n\n\n"
        "def design(*, N: CompileTime[int]):\n"
        "    depth()\n"
    ),
}


def test_the_key_follows_an_instance_bound_at_import(tmp_path):
    """An instance a module imports is source: editing the module it comes
    from changes the key.
    """
    for name, text in _SETTINGS_FILES.items():
        (tmp_path / f"{name}.py").write_text(text)
    sys.path.insert(0, str(tmp_path))

    def key():
        for name in _SETTINGS_FILES:
            sys.modules.pop(name, None)
        gen = importlib.import_module("eager_design").design
        return _compute_recipe_hash(gen, {"N": 1}, (), ())

    try:
        before = key()
        settings = tmp_path / "eager_settings.py"
        settings.write_text(settings.read_text().replace("depth = 2", "depth = 32"))
        assert key() != before
    finally:
        sys.path.remove(str(tmp_path))
        for name in _SETTINGS_FILES:
            sys.modules.pop(name, None)


def test_hash_is_24_hex_chars():
    d = CompilableDesign(_gemm_gen())
    hex_str = d._compute_cache_hash()
    assert len(hex_str) == 24
    assert all(c in "0123456789abcdef" for c in hex_str)


def test_hash_is_valid_python_hash():
    """__hash__ must return a valid Python hash (fits in a signed int, != -1)."""
    d = CompilableDesign(_gemm_gen())
    h = hash(d)
    assert isinstance(h, int)
    assert h != -1
    # Must be usable as a dict/set key.
    mapping = {d: "ok"}
    assert mapping[d] == "ok"


# ---------------------------------------------------------------------------
# get_artifacts before compile
# ---------------------------------------------------------------------------


def test_get_artifacts_returns_none_before_compile():
    d = CompilableDesign(_gemm_gen())
    assert d.get_artifacts() is None


# ---------------------------------------------------------------------------
# split_runtime_args
# ---------------------------------------------------------------------------


def test_split_all_positional_tensors():
    def f(a: In, b: Out, *, N: CompileTime[int]):
        pass

    d = CompilableDesign(f, compile_kwargs={"N": 256})
    x, y = object(), object()
    tensors, scalars = d.split_runtime_args((x, y), {})
    assert tensors == [x, y]
    assert scalars == {}


def test_split_tensor_and_scalar_kwarg():
    gen = _scalar_gen()
    d = CompilableDesign(gen, compile_kwargs={"N": 512})
    a, c = object(), object()
    tensors, scalars = d.split_runtime_args((a, c), {"alpha": 0.5})
    assert tensors == [a, c]
    assert scalars == {"alpha": 0.5}


def test_split_inout_classified_as_tensor():
    def f(x: InOut, *, M: CompileTime[int]):
        pass

    d = CompilableDesign(f, compile_kwargs={"M": 128})
    obj = object()
    tensors, scalars = d.split_runtime_args((obj,), {})
    assert tensors == [obj]
    assert scalars == {}


def test_split_all_kwargs_tensors():
    def f(a: In, b: Out, *, N: CompileTime[int]):
        pass

    d = CompilableDesign(f, compile_kwargs={"N": 256})
    x, y = object(), object()
    tensors, scalars = d.split_runtime_args((), {"a": x, "b": y})
    assert tensors == [x, y]
    assert scalars == {}


def test_split_compile_params_excluded_from_walk():
    """compile_kwargs params must not consume runtime positional args."""

    def f(a: In, *, M: CompileTime[int]):
        pass

    d = CompilableDesign(f, compile_kwargs={"M": 512})
    obj = object()
    tensors, scalars = d.split_runtime_args((obj,), {})
    assert tensors == [obj]


def test_split_empty_args_and_kwargs():
    def f(a: In, *, N: CompileTime[int]):
        pass

    d = CompilableDesign(f, compile_kwargs={"N": 256})
    tensors, scalars = d.split_runtime_args((), {})
    assert tensors == []
    assert scalars == {}


def test_split_scalar_positional_arg():
    def f(a: In, alpha: float, *, N: CompileTime[int]):
        pass

    d = CompilableDesign(f, compile_kwargs={"N": 256})
    obj = object()
    tensors, scalars = d.split_runtime_args((obj, 0.5), {})
    assert tensors == [obj]
    assert scalars.get("alpha") == 0.5


def test_split_path_generator_passes_everything_as_tensors():
    d = CompilableDesign(Path("/nonexistent/design.mlir"))
    a, b = object(), object()
    tensors, scalars = d.split_runtime_args((a, b), {"extra": 1})
    assert tensors == [a, b]
    assert scalars == {"extra": 1}


# ---------------------------------------------------------------------------
# to_json / from_json round-trip
# ---------------------------------------------------------------------------


def test_to_json_is_valid_json():
    gen = _gemm_gen()
    d = CompilableDesign(gen, compile_kwargs={"M": 512})
    data = json.loads(d.to_json())
    assert isinstance(data, dict)


def test_to_json_contains_all_fields():
    gen = _gemm_gen()
    d = CompilableDesign(
        gen,
        use_cache=False,
        compile_kwargs={"M": 512, "K": 256, "N": 128},
        aiecc_flags=["--verbose"],
        compile_flags=["-O3"],
        source_files=["kernel.cc"],
        include_paths=["/opt/inc"],
        object_files=["add.o"],
        insts_only=True,
    )
    data = json.loads(d.to_json())
    assert data["use_cache"] is False
    assert data["compile_kwargs"] == {
        "M": ["int", 512],
        "K": ["int", 256],
        "N": ["int", 128],
    }
    assert data["aiecc_flags"] == ["--verbose"]
    assert data["compile_flags"] == ["-O3"]
    assert "kernel.cc" in data["source_files"][0]
    assert "opt/inc" in data["include_paths"][0].replace("\\", "/")
    assert "add.o" in data["object_files"][0]
    assert data["full_elf"] is False
    assert data["insts_only"] is True
    assert "generator_name" in data
    assert "cache_hash" in data


def test_to_json_compile_kwargs_typed_encoding():
    import numpy as np

    gen = _gemm_gen()
    d = CompilableDesign(gen, compile_kwargs={"M": 512, "dtype": np.float32})
    data = json.loads(d.to_json())
    # int values are encoded with type tag
    assert data["compile_kwargs"]["M"] == ["int", 512]
    # unknown types fall back to ["str", repr-string]
    assert data["compile_kwargs"]["dtype"][0] == "str"
    assert isinstance(data["compile_kwargs"]["dtype"][1], str)


def test_from_json_requires_generator():
    gen = _gemm_gen()
    d = CompilableDesign(gen, compile_kwargs={"M": 512})
    with pytest.raises(ValueError, match="generator must be supplied"):
        CompilableDesign.from_json(d.to_json(), generator=None)


def test_from_json_restores_use_cache():
    gen = _gemm_gen()
    d = CompilableDesign(gen, use_cache=False)
    d2 = CompilableDesign.from_json(d.to_json(), generator=gen)
    assert d2.use_cache is False


def test_from_json_restores_flags():
    gen = _gemm_gen()
    d = CompilableDesign(gen, aiecc_flags=["--verbose"], compile_flags=["-O3"])
    d2 = CompilableDesign.from_json(d.to_json(), generator=gen)
    assert d2.aiecc_flags == ("--verbose",)
    assert d2.compile_flags == ("-O3",)


@pytest.mark.parametrize("mode", ["full_elf", "insts_only"])
def test_from_json_restores_compilation_mode(mode):
    gen = _gemm_gen()
    d2 = CompilableDesign.from_json(
        CompilableDesign(gen, **{mode: True}).to_json(), generator=gen
    )
    assert getattr(d2, mode) is True


def test_from_json_restores_source_and_include_paths():
    gen = _gemm_gen()
    d = CompilableDesign(gen, source_files=["k.cc"], include_paths=["/opt"])
    d2 = CompilableDesign.from_json(d.to_json(), generator=gen)
    assert any("k.cc" in str(sf) for sf in d2.source_files)
    assert any("opt" in str(p).replace("\\", "/") for p in d2.include_paths)


def test_from_json_with_object_files():
    gen = _gemm_gen()
    d = CompilableDesign(gen, object_files=["add.o"])
    d2 = CompilableDesign.from_json(d.to_json(), generator=gen)
    assert any("add.o" in str(of) for of in d2.object_files)


def test_from_json_compile_kwargs_round_trip_typed():
    gen = _gemm_gen()
    d = CompilableDesign(gen, compile_kwargs={"M": 512})
    d2 = CompilableDesign.from_json(d.to_json(), generator=gen)
    # int values are round-tripped exactly (not as strings)
    assert d2.compile_kwargs["M"] == 512
    assert isinstance(d2.compile_kwargs["M"], int)


# ---------------------------------------------------------------------------
# generate_mlir: compile param validation (no MLIR generation needed)
# ---------------------------------------------------------------------------


def test_generate_mlir_raises_type_error_for_missing_compile_param():
    """TypeError when a required CompileTime[T] param is absent from compile_kwargs."""

    def gen(*, M: CompileTime[int], K: CompileTime[int]):
        pass

    d = CompilableDesign(gen, compile_kwargs={"M": 512})  # K missing

    with pytest.raises(TypeError, match="compile_kwargs do not match"):
        d.generate_mlir()


def test_generate_mlir_type_error_message_includes_generator_name():

    def my_special_gen(*, M: CompileTime[int]):
        pass

    d = CompilableDesign(my_special_gen, compile_kwargs={})  # M missing

    with pytest.raises(TypeError, match="my_special_gen"):
        d.generate_mlir()


def test_generate_mlir_injects_compile_context():
    """CompileContext values must be visible via get_compile_arg() inside the generator."""

    observed = {}

    def gen(*, M: CompileTime[int], K: CompileTime[int]):
        observed["M"] = get_compile_arg("M")
        observed["K"] = get_compile_arg("K")
        # Return a real (empty) MLIR module via the unplaced path.

        with mlir_mod_ctx() as ctx:
            pass
        return ctx.module

    d = CompilableDesign(gen, compile_kwargs={"M": 256, "K": 64})
    d.generate_mlir()

    assert observed["M"] == 256
    assert observed["K"] == 64


def test_generate_mlir_leaves_earlier_external_function_instances_out():
    """Stale ExternalFunction instances must not leak into a new generation."""

    stale = object()
    ExternalFunction._instances.add(stale)

    def gen(*, M: CompileTime[int]):
        assert stale not in get_compile_arg("_iron_kernel_registry")

        with mlir_mod_ctx() as ctx:
            pass
        return ctx.module

    d = CompilableDesign(gen, compile_kwargs={"M": 1})
    d.generate_mlir()


def test_generate_mlir_unplaced_style_uses_return_value():
    """When generator returns a module object, generate_mlir must use it (not ctx.module).

    Option B memoization re-parses the cached MLIR text into a fresh Module
    per call, so identity is not preserved — content equivalence is the
    contract.
    """

    with mlir_mod_ctx() as ctx:
        pass
    real_module = ctx.module
    expected_text = str(real_module)

    def gen(*, M: CompileTime[int]):
        return real_module  # unplaced style

    d = CompilableDesign(gen, compile_kwargs={"M": 1})
    result = d.generate_mlir()
    assert str(result) == expected_text


# ---------------------------------------------------------------------------
# generate_mlir: Guard 2-A and 2-B validation
# ---------------------------------------------------------------------------


def test_construction_rejects_tensor_name_in_compile_kwargs():
    """compile_kwargs may hold only a type for a name annotated In/Out/InOut.

    Rejected at construction, not generation: `a` is a real parameter, so the
    design would otherwise be hashable and the misplaced key would reach the
    cache key before anything generated.
    """

    def gen(a: In, *, M: CompileTime[int]):
        pass

    with pytest.raises(TypeError, match="runtime tensors"):
        CompilableDesign(gen, compile_kwargs={"a": object(), "M": 1})


def test_generate_mlir_guard_2b_unknown_key_in_compile_kwargs():
    """compile_kwargs must not contain keys absent from the generator signature."""

    def gen(a: In, *, M: CompileTime[int]):
        pass

    d = CompilableDesign(gen, compile_kwargs={"M": 1, "NOSUCHPARAM": 99})
    with pytest.raises(TypeError, match="not in the generator signature"):
        d.generate_mlir()


def test_generate_mlir_dispatch_param_receives_identity(npu2_device):
    """Dynamic parameters carry identity; specialization still supplies constants."""
    from aie.iron import Program, Runtime
    from aie.utils.compile.jit.markers import _DispatchParameter

    observed = {}

    def gen(*, scale: DispatchTime[np.int32], M: CompileTime[int]):
        observed["scale"] = scale
        return Program(
            NPU2Col1(), Runtime(lambda value: None, [scale])
        ).resolve_program()

    d = CompilableDesign(gen, compile_kwargs={"M": 1})
    d.generate_mlir()

    assert isinstance(observed["scale"], _DispatchParameter)
    assert observed["scale"].name == "scale"
    assert observed["scale"].scalar_type is np.int32

    static = d.specialize(scale=5)
    static.generate_mlir()
    assert observed["scale"] == 5
    assert type(observed["scale"]) is np.int32


@pytest.mark.parametrize(
    "dtype",
    [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64],
)
@pytest.mark.parametrize("boundary", ["min", "max"])
def test_specialized_dispatch_runtime_constant_preserves_dtype(
    dtype, boundary, npu2_device
):
    """Generate real IR for every scalar width, without a compiler or an NPU."""
    from aie.helpers.util import np_dtype_to_mlir_type
    from aie.ir import IntegerAttr
    from aie.iron import Program, Runtime

    observed = {}
    literal = int(getattr(np.iinfo(dtype), boundary))

    def gen(*, value: DispatchTime[dtype]):
        assert type(value) is dtype

        def sequence(scalar):
            observed["type"] = str(scalar.type)
            observed["expected_type"] = str(np_dtype_to_mlir_type(dtype))
            observed["value"] = IntegerAttr(scalar.owner.attributes["value"]).value

        return Program(NPU2Col1(), Runtime(sequence, [value])).resolve_program()

    design = CompilableDesign(gen).specialize(value=literal)
    module = design.generate_mlir()
    assert module.operation.verify()
    assert design.dispatch_params == []
    assert type(design.compile_kwargs["value"]) is int
    assert observed["type"] == observed["expected_type"]
    # MLIR's signless/index attributes may print uint64's high bit as negative;
    # compare exact bit patterns so neither narrowing nor sign extension passes.
    mask = (1 << (np.dtype(dtype).itemsize * 8)) - 1
    assert observed["value"] & mask == literal & mask


def test_dispatch_default_remains_dynamic_during_generation(npu2_device):
    from aie.iron import Program, Runtime
    from aie.utils.compile.jit.markers import _DispatchParameter

    observed = []

    def gen(*, scale: DispatchTime[np.int32] = 3):
        observed.append(scale)
        return Program(
            NPU2Col1(), Runtime(lambda value: None, [scale])
        ).resolve_program()

    design = CompilableDesign(gen)
    design.generate_mlir()
    assert len(observed) == 1
    assert isinstance(observed[0], _DispatchParameter)
    assert observed[0].scalar_type is np.int32
    assert design.dispatch_params == ["scale"]
    assert design.compile_kwargs == {}
    assert design.split_runtime_args((), {}) == ([], {"scale": 3})


def test_generate_mlir_raises_on_verification_failure():
    """A generated module that fails verify() is reported, not built."""
    from aie.ir import IntegerType, MLIRError, Operation

    def gen(*, M: CompileTime[int]):
        with mlir_mod_ctx() as ctx:
            Operation.create(
                "arith.addi", results=[IntegerType.get_signless(32)], operands=[]
            )
        return ctx.module

    d = CompilableDesign(gen, compile_kwargs={"M": 1})
    with pytest.raises(MLIRError, match="expected 2 operands"):
        d.generate_mlir()


def test_split_runtime_args_path_generator_filters_kernel_objects():
    """Kernel/ExternalFunction instances must be stripped even for Path generators."""

    d = CompilableDesign(Path("/nonexistent/design.mlir"))
    k = Kernel("my_func", "my_func.o")
    a, b = object(), object()
    tensors, scalars = d.split_runtime_args((a, k, b), {})
    assert k not in tensors
    assert a in tensors
    assert b in tensors


# ---------------------------------------------------------------------------
# transform
# ---------------------------------------------------------------------------


def test_parse_dma_sizes_matches_real_mlir_format(tmp_path):
    """Reads element counts directly from the runtime_sequence's typed args
    on a sample matching what aiecc emits.
    """

    sample_mlir = """\
module {
  aie.device(npu1) {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @of_in(%shim, MM2S, 0)
    aie.shim_dma_allocation @of_out(%shim, S2MM, 0)
    aie.runtime_sequence(%arg0: memref<1024xi32>, %arg1: memref<1024xi32>) {
      %c0_i32 = arith.constant 0 : i32
      %c1024_i32 = arith.constant 1024 : i32
      %0 = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%arg0 : memref<1024xi32> offset = %c0_i32 len = %c1024_i32 sizes = [1, 1, 1, 1024] strides = [0, 0, 0, 1]) {burst_length = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%0)
      %1 = aiex.dma_configure_task_for @of_out {
        aie.dma_bd(%arg1 : memref<1024xi32> offset = %c0_i32 len = %c1024_i32 sizes = [1, 1, 1, 1024] strides = [0, 0, 0, 1]) {burst_length = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%1)
      aiex.dma_await_task(%0)
      aiex.dma_await_task(%1)
    }
  }
}
"""
    mlir_path = tmp_path / "input_with_addresses.mlir"
    mlir_path.write_text(sample_mlir)
    sizes = parse_dma_sizes(tmp_path)
    assert sizes == [1024 * 32, 1024 * 32], f"Expected i32 bits, got {sizes}"


def test_parse_dma_sizes_counts_a_block_type_by_its_block(tmp_path):
    """A block float memref holds one element per block, not per value.

    The host holds that buffer as bytes, so only a footprint in bits makes the
    two comparable; counting elements made a bfp16ebs8 argument look nine times
    smaller than the host tensor covering exactly the same memory.
    """
    sample_mlir = """\
module {
  aie.device(npu2) {
    aie.runtime_sequence(%arg0: memref<2048x!aiex.bfp<"v8bfp16ebs8">>) {
      aie.end
    }
  }
}
"""
    mlir_path = tmp_path / "input_with_addresses.mlir"
    mlir_path.write_text(sample_mlir)
    sizes = parse_dma_sizes(tmp_path)
    # 2048 blocks, 9 bytes each: the 18432 bytes the host encodes for 128x128.
    assert sizes == [2048 * 72], f"Expected block bits, got {sizes}"
    assert sizes[0] // 8 == 18432


@pytest.mark.parametrize(
    "signature,expected",
    [
        (
            "%n: i32, %a: memref<16x32xi16>, %offset: index, "
            "%b: memref<1024xi32>, %flags: ui64",
            [512 * 16, 1024 * 32],
        ),
        (
            "%a: memref<512xi32>, %unsupported: f32, %b: memref<1024xi32>",
            None,
        ),
        ("%n: i32, %offset: index, %flags: ui64", None),
    ],
    ids=["interleaved-dispatch-scalars", "unsupported-float", "scalar-only"],
)
def test_parse_dma_sizes_keeps_only_supported_host_tensor_capacities(
    tmp_path, signature, expected
):
    (tmp_path / "input_with_addresses.mlir").write_text(
        "module { aie.device(npu1) { aie.runtime_sequence(" + signature + ") { } } }"
    )
    assert parse_dma_sizes(tmp_path) == expected


def test_parse_dma_sizes_handles_repeated_transfer(tmp_path):
    """matmul-style: the same host arg can carry several dma_bd ops (one per
    tile_row reload, or both an MM2S fill and S2MM drain on an InOut buffer).
    Reading the runtime_sequence arg type — instead of summing dma_bd lens —
    means this case Just Works without any per-arg accumulator.
    """

    sample_mlir = """\
module {
  aie.device(npu1) {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @of_in(%shim, MM2S, 0)
    aie.shim_dma_allocation @of_in_again(%shim, MM2S, 1)
    aie.runtime_sequence(%arg0: memref<1024xi32>) {
      %c0_i32 = arith.constant 0 : i32
      %c1024_i32 = arith.constant 1024 : i32
      %0 = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%arg0 : memref<1024xi32> offset = %c0_i32 len = %c1024_i32 sizes = [1, 1, 1, 1024] strides = [0, 0, 0, 1]) {burst_length = 0 : i32}
        aie.end
      }
      %1 = aiex.dma_configure_task_for @of_in_again {
        aie.dma_bd(%arg0 : memref<1024xi32> offset = %c0_i32 len = %c1024_i32 sizes = [1, 1, 1, 1024] strides = [0, 0, 0, 1]) {burst_length = 0 : i32}
        aie.end
      }
    }
  }
}
"""
    (tmp_path / "input_with_addresses.mlir").write_text(sample_mlir)
    sizes = parse_dma_sizes(tmp_path)
    assert sizes == [1024 * 32], f"Expected i32 bits (signature-based), got {sizes}"


def test_parse_dma_sizes_handles_disjoint_fan_out(tmp_path):
    """Multi-column fan-out: one host arg fans into N disjoint per-column
    DMAs.  The runtime_sequence arg type still reports the full buffer size,
    no DMA accounting needed.
    """

    sample_mlir = """\
module {
  aie.device(npu1) {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @of_in_a(%shim, MM2S, 0)
    aie.shim_dma_allocation @of_in_b(%shim, MM2S, 1)
    aie.runtime_sequence(%arg0: memref<1024xi32>) {
      %c0_i32 = arith.constant 0 : i32
      %c512_i32 = arith.constant 512 : i32
      %0 = aiex.dma_configure_task_for @of_in_a {
        aie.dma_bd(%arg0 : memref<1024xi32> offset = %c0_i32 len = %c512_i32 sizes = [1, 1, 1, 512] strides = [0, 0, 0, 1]) {burst_length = 0 : i32}
        aie.end
      }
      %1 = aiex.dma_configure_task_for @of_in_b {
        aie.dma_bd(%arg0 : memref<1024xi32> offset = %c512_i32 len = %c512_i32 sizes = [1, 1, 1, 512] strides = [0, 0, 0, 1]) {burst_length = 0 : i32}
        aie.end
      }
    }
  }
}
"""
    (tmp_path / "input_with_addresses.mlir").write_text(sample_mlir)
    sizes = parse_dma_sizes(tmp_path)
    assert sizes == [1024 * 32], f"Expected i32 bits (union), got {sizes}"


def test_parse_dma_sizes_picks_uncalled_root_when_helper_present(tmp_path):
    """If a module declares a main runtime_sequence + a helper invoked via
    aiex.run, the parser must pick the main (call-graph root) regardless of
    declaration order — the helper's args must NOT be reported.
    """

    # Layout matches test/aiecc/cpp_expand_load_pdis.mlir: @main's sequence
    # @sequence configures @helper-device and runs its sequence @helper_seq.
    # The helper device is declared FIRST so any "pick first sequence in
    # source order" heuristic would pick the wrong one; the call-graph-root
    # algorithm must pick @sequence.
    sample_mlir = """\
module {
  aie.device(npu2) @helper {
    aie.runtime_sequence @helper_seq(%h0: memref<2048xi32>) {
    }
  }
  aie.device(npu2) @main {
    aie.runtime_sequence @sequence(%a: memref<1024xi32>, %b: memref<1024xi32>) {
      aiex.configure @helper {
        aiex.run @helper_seq(%a) : (memref<1024xi32>)
      }
    }
  }
}
"""
    (tmp_path / "input_with_addresses.mlir").write_text(sample_mlir)
    sizes = parse_dma_sizes(tmp_path)
    assert sizes == [1024 * 32, 1024 * 32], f"Expected main's args in bits, got {sizes}"


def test_parse_dma_sizes_returns_none_when_multi_device_has_multiple_roots(tmp_path):
    """Multi-device modules with more than one top-level runtime_sequence
    can't be unambiguously matched to a flat host tensor list — bail rather
    than validate against the wrong signature.
    """

    sample_mlir = """\
module {
  aie.device(npu1) {
    aie.runtime_sequence @dev_a_main(%x: memref<1024xi32>) {
    }
  }
  aie.device(npu2) {
    aie.runtime_sequence @dev_b_main(%y: memref<2048xi32>) {
    }
  }
}
"""
    (tmp_path / "input_with_addresses.mlir").write_text(sample_mlir)
    assert parse_dma_sizes(tmp_path) is None


def test_parse_dma_sizes_selects_explicit_multi_device_entry(tmp_path):
    sample_mlir = """\
module {
    aie.device(npu1) @first {
        aie.runtime_sequence @run(%x: memref<1024xi32>) {
    }
    }
    aie.device(npu2) @second {
        aie.runtime_sequence @run(%y: memref<2048xi16>) {
    }
    }
}
"""
    (tmp_path / "input_with_addresses.mlir").write_text(sample_mlir)
    assert parse_dma_sizes(tmp_path, entry="second:run") == [2048 * 16]


def test_parse_dma_sizes_returns_none_for_dynamic_shape_arg(tmp_path):
    """A dynamic-dim memref arg means the kernel's host contract isn't a
    fixed element count — skip validation rather than guess."""

    sample_mlir = """\
module {
  aie.device(npu1) {
    aie.runtime_sequence(%arg0: memref<?xi32>) {
    }
  }
}
"""
    (tmp_path / "input_with_addresses.mlir").write_text(sample_mlir)
    assert parse_dma_sizes(tmp_path) is None


def test_parse_dma_sizes_returns_none_for_unparseable_text(tmp_path):
    """Garbage in the file must come back as None, not raise."""

    (tmp_path / "input_with_addresses.mlir").write_text("not actually MLIR\n")
    assert parse_dma_sizes(tmp_path) is None


def test_parse_dma_sizes_returns_none_when_file_missing(tmp_path):
    """Absent input_with_addresses.mlir must return None, not raise."""

    assert parse_dma_sizes(tmp_path) is None


def test_compute_hash_changes_when_active_device_changes_arch():
    """Cross-compile correctness: switching the iron-active device to a
    different-arch NPU must change the design's cache-key hash, so a
    Strix-cross-compile of the same generator doesn't silently collide
    with a Phoenix compile in the per-design cache directory.

    Regression for the case where _compute_hash used DefaultNPURuntime
    (XRT-detected hardware, fixed) instead of iron.get_current_device()
    (override-aware) — designs with no per-arch source files (e.g. an
    inline passthrough) hit cache collision until the hash started
    tracking the iron-active device.
    """
    gen = _gemm_gen()
    cd = CompilableDesign(gen, compile_kwargs={"M": 64, "K": 64, "N": 64})

    with set_current_device(NPU1Col1()):
        h_phx = cd._compute_cache_hash()
    with set_current_device(NPU2Col1()):
        h_strix = cd._compute_cache_hash()

    assert (
        h_phx != h_strix
    ), f"Phoenix and Strix cache hashes must differ; both were {h_phx}"


def test_kernels_mm_mac_dims_per_arch():
    """kernels.mm exposes per-arch MMUL geometry via .mac_dims so designs
    can drive their DMA layout transforms from the kernel itself instead
    of hardcoding for one NPU generation.

    Regression for the matmul example that used to hardcode (4, 4, 4)
    and silently produce garbage on AIE2P, which uses (4, 4, 8) for the
    same i16/i16 dtype combo.
    """
    import aie.iron.kernels as kernels
    import numpy as np

    with set_current_device(NPU1Col1()):
        mm_aie2 = kernels.mm(
            dim_m=64, dim_k=64, dim_n=64, input_dtype=np.int16, output_dtype=np.int16
        )
    with set_current_device(NPU2Col1()):
        mm_aie2p = kernels.mm(
            dim_m=64, dim_k=64, dim_n=64, input_dtype=np.int16, output_dtype=np.int16
        )

    assert mm_aie2.mac_dims == (
        4,
        4,
        4,
    ), f"AIE2 i16/i16 mac_dims expected (4, 4, 4), got {mm_aie2.mac_dims}"
    assert mm_aie2p.mac_dims == (
        4,
        4,
        8,
    ), f"AIE2P i16/i16 mac_dims expected (4, 4, 8), got {mm_aie2p.mac_dims}"


def test_compile_mixed_explicit_paths_raises():
    """Passing only one of (xclbin_path, inst_path) is rejected up front."""

    def gen():
        pass

    cd = CompilableDesign(gen)
    with pytest.raises(ValueError, match="must be set together"):
        cd.compile(xclbin_path="/tmp/foo.xclbin", inst_path=None)
    with pytest.raises(ValueError, match="must be set together"):
        cd.compile(xclbin_path=None, inst_path="/tmp/foo.bin")


def test_compile_preserves_positional_image(tmp_path, monkeypatch):
    design = CompilableDesign(_gemm_gen(), insts_only=True)
    insts = tmp_path / "insts.bin"
    image = tmp_path / "image.mlir"
    calls = []
    monkeypatch.setattr(
        design,
        "_compile_insts_only",
        lambda inst_path, image_path: calls.append((inst_path, image_path)),
    )

    design.compile(None, insts, None, None, None, image)

    assert calls == [(insts, image.resolve())]


def test_non_full_elf_allows_raw_multi_device_mlir(tmp_path):
    mlir_path = tmp_path / "design.mlir"
    mlir_path.write_text("module { aie.device(npu1) @a {} aie.device(npu1) @b {} }")

    design = CompilableDesign(mlir_path)
    design.generate_mlir()

    assert design.full_elf is False


def test_inferred_full_elf_rejects_standard_paths_after_generation(tmp_path):
    mlir_path = tmp_path / "design.mlir"
    mlir_path.write_text(
        "module attributes {iron.configuration_count = 2 : i32, "
        'iron.entry = "main:sequence"} {}'
    )
    design = CompilableDesign(mlir_path)

    design.generate_mlir()

    with pytest.raises(ValueError, match="requires full-ELF compilation"):
        design.compile(
            xclbin_path=tmp_path / "design.xclbin",
            inst_path=tmp_path / "insts.bin",
        )


def test_iron_jit_infers_full_elf_for_composed_program():
    @jit
    def generate():
        runtime_a = Runtime(lambda: None, [])
        runtime_b = Runtime(lambda: None, [])
        configuration_a = DeviceConfiguration(NPU2Col1(), runtimes=[runtime_a])
        configuration_b = DeviceConfiguration(NPU2Col1(), runtimes=[runtime_b])
        return Program.compose(
            [configuration_a, configuration_b], entry=runtime_a
        ).resolve_program()

    mlir = generate.as_mlir()

    assert generate.compilable.full_elf is True
    assert "iron.configuration_count = 2 : i32" in mlir


@pytest.mark.parametrize("full_elf", [True, False])
def test_no_full_elf_builds_for_a_device_that_cannot_dispatch_one(tmp_path, full_elf):
    # Two configurations infer a full ELF; one asks for it.
    mlir_path = tmp_path / "design.mlir"
    mlir_path.write_text(
        "module attributes {iron.configuration_count = 2 : i32, "
        'iron.entry = "a:sequence"} '
        "{ aie.device(npu1_1col) @a {} aie.device(npu1_1col) @b {} }"
        if not full_elf
        else "module { aie.device(npu1_1col) @a {} }"
    )
    design = CompilableDesign(mlir_path, full_elf=full_elf)
    with pytest.raises(ValueError, match="npu1_1col does not dispatch a full ELF"):
        design.compile()


@pytest.mark.parametrize(
    "expand_load_pdis,expected",
    [
        (None, []),
        (False, ["--expand-load-pdis=false"]),
        (True, ["--expand-load-pdis=true"]),
    ],
)
def test_program_attributes_select_aiecc_options(tmp_path, expand_load_pdis, expected):
    attributes = (
        ""
        if expand_load_pdis is None
        else f" attributes {{iron.expand_load_pdis = {str(expand_load_pdis).lower()}}}"
    )
    mlir_path = tmp_path / "design.mlir"
    mlir_path.write_text(f"module{attributes} {{}}")
    design = CompilableDesign(mlir_path)

    assert design._generated_for(full_elf=True).aiecc_options == expected


def test_scratchpad_parameters_ask_for_their_params_file(tmp_path):
    mlir_path = tmp_path / "design.mlir"
    mlir_path.write_text("module { aiex.scratchpad_parameter @n : i32 }")
    design = CompilableDesign(mlir_path)

    assert design._generated_for(full_elf=True).aiecc_options == [
        "--get-scratchpad-parameters"
    ]


def test_program_reconfiguration_options_reach_aiecc(tmp_path):
    runtime = Runtime(lambda: None, [])
    with mlir_mod_ctx():
        module = Program.compose(
            [DeviceConfiguration(NPU2Col1(), runtimes=[runtime])],
            entry=runtime,
            reconfig_teardown=True,
            reconfig_init_entry=False,
            load_pdi_to_ctrl_pkt=True,
        ).resolve_program()
        mlir_path = tmp_path / "design.mlir"
        mlir_path.write_text(str(module))
    design = CompilableDesign(mlir_path)

    assert design._generated_for(full_elf=True).aiecc_options == [
        "--reconfig-teardown=true",
        "--reconfig-init-entry=false",
        "--load-pdi-to-ctrl-pkt=true",
    ]


def test_single_configuration_program_reconfiguration_options():
    with mlir_mod_ctx():
        module = Program(
            NPU2Col1(),
            Runtime(lambda: None, []),
            reconfig_teardown=False,
            reconfig_init_entry=True,
        ).resolve_program()
        attributes = module.operation.attributes
        assert attributes["iron.reconfig_teardown"].value is False
        assert attributes["iron.reconfig_init_entry"].value is True


@pytest.mark.parametrize("compose", [False, True])
def test_program_loads_configurations_one_way(compose):
    runtime = Runtime(lambda: None, [])
    with pytest.raises(ValueError, match="cannot both be True"):
        if compose:
            Program.compose(
                [DeviceConfiguration(NPU2Col1(), runtimes=[runtime])],
                entry=runtime,
                expand_load_pdis=True,
                load_pdi_to_ctrl_pkt=True,
            )
        else:
            Program(
                NPU2Col1(), runtime, expand_load_pdis=True, load_pdi_to_ctrl_pkt=True
            )


@pytest.mark.parametrize(
    "attribute,inferred",
    [
        (None, False),
        ("iron.reconfig_teardown = false", False),
        ("iron.expand_load_pdis = true", False),
        ("iron.reconfig_teardown = true", True),
        ("iron.reconfig_init_entry = true", True),
        ("iron.load_pdi_to_ctrl_pkt = true", True),
    ],
)
def test_reconfiguration_option_implies_full_elf(tmp_path, attribute, inferred):
    mlir_path = tmp_path / "design.mlir"
    attributes = "" if attribute is None else f" attributes {{{attribute}}}"
    mlir_path.write_text(f"module{attributes} {{}}")
    design = CompilableDesign(mlir_path)

    assert design._infer_full_elf() is inferred
    assert design.full_elf is inferred


def test_reconfiguration_option_rejects_standard_paths_before_aiecc(
    tmp_path, monkeypatch
):
    mlir_path = tmp_path / "design.mlir"
    mlir_path.write_text("module attributes {iron.reconfig_teardown = true} {}")
    monkeypatch.setattr(
        compilabledesign_module,
        "compile_mlir_module",
        lambda **kwargs: pytest.fail("aiecc ran"),
    )
    design = CompilableDesign(mlir_path)

    with pytest.raises(ValueError, match="requires full-ELF compilation"):
        design.compile(
            xclbin_path=tmp_path / "design.xclbin",
            inst_path=tmp_path / "insts.bin",
        )


def _write_full_elf_config(directory: Path, main_instances: list[str]) -> None:
    (directory / "full_elf_config.json").write_text(
        json.dumps(
            {
                "xrt-kernels": [
                    {"name": "main", "instance": [{"id": i} for i in main_instances]}
                ]
            }
        )
    )


def _compile_full_elf(tmp_path, monkeypatch, instances, aiecc_flags=(), attributes=""):
    """Compile with aiecc faked to write a full ELF whose main device holds `instances`."""
    mlir_path = tmp_path / "design.mlir"
    mlir_path.write_text(
        f"module attributes {{{attributes}}} {{}}" if attributes else "module {}"
    )

    def fake_compile_mlir_module(**kwargs):
        Path(kwargs["full_elf_path"]).touch()
        _write_full_elf_config(kwargs["work_dir"], instances)

    monkeypatch.setattr(
        compilabledesign_module,
        "compile_external_kernels",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        compilabledesign_module, "compile_mlir_module", fake_compile_mlir_module
    )
    monkeypatch.setattr(
        compilabledesign_module._manifest, "record", lambda *args, **kwargs: None
    )
    design = CompilableDesign(mlir_path, aiecc_flags=list(aiecc_flags))
    design.compile(full_elf_path=tmp_path / "design.elf")
    return design


@pytest.mark.parametrize(
    "aiecc_flags,attributes,init",
    [
        ([], "", False),
        (["-reconfig-init-entry=1"], "", True),
        # The Program's option follows aiecc_flags, so it wins.
        (["--reconfig-init-entry"], "iron.reconfig_init_entry = false", False),
    ],
)
def test_full_elf_init_entry_resolves_last_option(
    tmp_path, monkeypatch, npu2_device, aiecc_flags, attributes, init
):
    design = _compile_full_elf(
        tmp_path, monkeypatch, ["reconfig_init", "sequence"], aiecc_flags, attributes
    )

    assert design._full_elf_kernel_name == (
        "main:sequence" if init else "main:reconfig_init"
    )
    assert design._full_elf_init_entry == init


def test_full_elf_init_entry_recorded_only_if_built(tmp_path, monkeypatch, npu2_device):
    # aiecc adds no init entry to a device without a load_pdi to expand.
    design = _compile_full_elf(
        tmp_path, monkeypatch, ["sequence"], ["--reconfig-init-entry"]
    )

    assert design._full_elf_kernel_name == "main:sequence"
    assert design._full_elf_init_entry is False


def test_full_elf_kernel_name_skips_init_entry(tmp_path):
    _write_full_elf_config(tmp_path, ["reconfig_init", "sequence"])

    parse = CompilableDesign._parse_full_elf_kernel_name
    assert parse(tmp_path, init_entry=True) == "main:sequence"
    # A sequence a design names reconfig_init is an entry like any other.
    assert parse(tmp_path) == "main:reconfig_init"


def test_full_elf_init_entry_round_trips_through_manifest(tmp_path):
    manifest = compilabledesign_module._manifest
    manifest.record(
        tmp_path,
        [],
        [],
        full_elf_kernel="main:sequence",
        full_elf_init_entry=True,
    )
    assert manifest.resolve_full_elf_init_entry(tmp_path) is True
    manifest.record(tmp_path, [], [], full_elf_kernel="main:sequence")
    assert manifest.resolve_full_elf_init_entry(tmp_path) is False


def test_full_elf_kernel_name_selects_explicit_entry(tmp_path):
    (tmp_path / "full_elf_config.json").write_text(
        json.dumps(
            {
                "xrt-kernels": [
                    {"name": "first", "instance": [{"id": "run"}]},
                    {"name": "entry", "instance": [{"id": "sequence"}]},
                ]
            }
        )
    )

    assert (
        CompilableDesign._parse_full_elf_kernel_name(tmp_path, "entry:sequence")
        == "entry:sequence"
    )
    with pytest.raises(RuntimeError, match="does not contain entry"):
        CompilableDesign._parse_full_elf_kernel_name(tmp_path, "missing:sequence")


# ---------------------------------------------------------------------------
# specialize(): config overrides + CompileTime[T] kwargs
# ---------------------------------------------------------------------------


def test_config_param_names_matches_construction():
    """config_param_names() covers every ctor param except generator+kwargs."""
    from aie.utils.compile.jit.compilabledesign import config_param_names

    assert config_param_names(CompilableDesign) == {
        "use_cache",
        "compile_flags",
        "source_files",
        "include_paths",
        "aiecc_flags",
        "object_files",
        "full_elf",
        "insts_only",
    }


def test_specialize_binds_compile_kwargs():
    """Non-config overrides become CompileTime[T] kwargs."""
    d = CompilableDesign(_gemm_gen())
    s = d.specialize(M=512, K=256, N=128)
    assert s.compile_kwargs == {"M": 512, "K": 256, "N": 128}


def test_specialize_overrides_config():
    """A config-named override replaces that config on the new design."""
    d = CompilableDesign(_gemm_gen())
    assert d.full_elf is False
    s = d.specialize(full_elf=True)
    assert s.full_elf is True
    # original is unchanged (specialize returns a new design)
    assert d.full_elf is False


def test_specialize_preserves_other_config():
    """Config not mentioned in the override is carried over from self."""
    d = CompilableDesign(
        _gemm_gen(), aiecc_flags=["--dynamic-objFifos"], use_cache=False
    )
    s = d.specialize(full_elf=True, M=512)
    assert s.full_elf is True
    assert s.aiecc_flags == ("--dynamic-objFifos",)
    assert s.use_cache is False
    assert s.compile_kwargs == {"M": 512}


def test_specialize_preserves_updated_public_config():
    d = CompilableDesign(_gemm_gen())
    d.use_cache = False
    d.aiecc_flags = ("--verbose",)

    s = d.specialize(M=512)

    assert s.use_cache is False
    assert s.aiecc_flags == ("--verbose",)


def test_specialize_mixes_config_and_compile_kwargs():
    """A single call can override config and bind CompileTime[T] together."""
    d = CompilableDesign(_gemm_gen(), compile_kwargs={"M": 1})
    s = d.specialize(full_elf=True, M=512, K=256)
    assert s.full_elf is True
    # call-time compile kwargs win over pre-bound
    assert s.compile_kwargs == {"M": 512, "K": 256}


def test_specialize_config_lists_are_independent_copies():
    """Mutating the child's list config must not affect the parent."""
    d = CompilableDesign(_gemm_gen(), source_files=["a.cc"])
    s = d.specialize(full_elf=True)
    assert [p.name for p in s.source_files] == ["a.cc"]
    # tuples are immutable; the point is the child got its own copy, not a
    # shared alias -- equal by value, distinct config surface.
    assert s.source_files == d.source_files


def test_compile_pdi_path_requires_explicit_paths():
    """pdi_path without explicit xclbin_path + inst_path is rejected up front."""

    def gen():
        pass

    cd = CompilableDesign(gen)
    with pytest.raises(ValueError, match="pdi_path requires explicit"):
        cd.compile(pdi_path="/tmp/foo.pdi")


def test_compile_elf_path_requires_explicit_paths():
    """elf_path without explicit xclbin_path + inst_path is rejected up front."""

    def gen():
        pass

    cd = CompilableDesign(gen)
    with pytest.raises(ValueError, match="elf_path requires explicit"):
        cd.compile(elf_path="/tmp/foo.elf")


def test_compile_cpp_without_instructions_rejects_elf_path():
    cd = CompilableDesign(_gemm_gen())
    with pytest.raises(ValueError, match="elf_path requires explicit"):
        cd.compile(
            xclbin_path="/tmp/foo.xclbin",
            npu_cpp_path="/tmp/foo.cpp",
            elf_path="/tmp/foo.elf",
        )


def test_compile_npu_cpp_path_requires_explicit_paths():
    """npu_cpp_path without explicit xclbin_path is rejected up front."""

    def gen():
        pass

    cd = CompilableDesign(gen)
    with pytest.raises(ValueError, match="npu_cpp_path requires explicit"):
        cd.compile(npu_cpp_path="/tmp/foo.cpp")


def test_compile_full_elf_rejects_npu_cpp_path():
    """A full-ELF design bakes one static stream, leaving no sequence to
    re-express as a C++ builder."""
    d = CompilableDesign(_gemm_gen(), full_elf=True)
    with pytest.raises(NotImplementedError, match="npu_cpp_path"):
        d.compile(npu_cpp_path="/tmp/foo.cpp")


def test_compile_insts_only_rejects_npu_cpp_path():
    """An insts_only design builds no image, so it has nothing for npu_cpp_path
    to request the C++ builder of."""
    d = CompilableDesign(_gemm_gen(), insts_only=True)
    with pytest.raises(ValueError, match="insts_only design takes inst_path alone"):
        d.compile(npu_cpp_path="/tmp/foo.cpp")


def test_get_pdi_path_none_before_compile():
    """get_pdi_path() returns None when no compile has happened yet."""

    def gen():
        pass

    cd = CompilableDesign(gen)
    assert cd.get_pdi_path() is None


def test_get_pdi_paths_empty_before_compile():
    """get_pdi_paths() returns [] when no compile has happened yet."""

    def gen():
        pass

    cd = CompilableDesign(gen)
    assert cd.get_pdi_paths() == []


def test_get_cache_entry_none_before_compile():
    def gen():
        pass

    assert CompilableDesign(gen).get_cache_entry() is None


def test_get_cache_entry_names_what_the_directory_holds(tmp_path):
    """The entry lists each output by path and leaves out what is absent,
    whether the directory is a JIT-cache entry or a caller's <stem>.prj."""

    def gen():
        pass

    cd = CompilableDesign(gen)
    cd._kernel_dir = tmp_path
    cd._elf_path = tmp_path / "design.elf"
    cd._full_elf_kernel_name = "main:sequence"
    cd._xclbin_path = tmp_path / "final.xclbin"  # never written: left out
    for name in ("design.elf", "params.txt", "input_with_addresses.mlir", "main.pdi"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "op0_kernel.o").write_bytes(b"o")

    entry = cd.get_cache_entry()
    assert entry.directory == tmp_path
    assert entry.elf == tmp_path / "design.elf" and entry.xclbin is None
    assert entry.full_elf_kernel == "main:sequence"
    assert entry.insts is None and entry.dispatch_library is None
    assert entry.pdis == (tmp_path / "main.pdi",)
    assert entry.params == tmp_path / "params.txt"
    assert entry.lowered_mlir == tmp_path / "input_with_addresses.mlir"
    assert entry.objects == (tmp_path / "op0_kernel.o",)
    assert entry.manifest is None


# ---------------------------------------------------------------------------
# compile(): DispatchTime[T] guards -- these raise before any subprocess runs
# ---------------------------------------------------------------------------


def test_compile_dispatch_time_rejects_full_elf():
    """DispatchTime[T] + full_elf=True raises before any compilation is attempted."""
    d = CompilableDesign(_dispatch_gen(), compile_kwargs={"N": 512}, full_elf=True)
    with pytest.raises(NotImplementedError, match="full_elf"):
        d.compile()


def test_compile_dispatch_time_rejects_full_elf_path_kwarg():
    """Same guard via the full_elf_path= call-time kwarg, not just the config."""
    d = CompilableDesign(_dispatch_gen(), compile_kwargs={"N": 512})
    with pytest.raises(NotImplementedError, match="full_elf"):
        d.compile(full_elf_path="foo.elf")


@pytest.mark.parametrize("extra", [{"inst_path": "foo.bin"}, {"elf_path": "foo.elf"}])
def test_compile_dispatch_time_rejects_static_instruction_paths(extra):
    d = CompilableDesign(_dispatch_gen(), compile_kwargs={"N": 512})
    with pytest.raises(ValueError, match="no static instructions"):
        d.compile(xclbin_path="foo.xclbin", **extra)


def test_compile_dispatch_time_rejects_npu_cpp_path():
    """DispatchTime[T] designs already build their own C++ builder as the
    dispatch bridge; a caller-supplied npu_cpp_path would collide with it."""
    d = CompilableDesign(_dispatch_gen(), compile_kwargs={"N": 512})
    with pytest.raises(ValueError, match="dispatch bridge"):
        d.compile(xclbin_path="foo.xclbin", npu_cpp_path="foo.cpp")


def test_get_dispatch_lib_path_none_before_compile():
    """get_dispatch_lib_path() returns None when no compile has happened yet."""
    d = CompilableDesign(_dispatch_gen(), compile_kwargs={"N": 512})
    assert d.get_dispatch_lib_path() is None


def test_get_dispatch_lib_path_none_for_non_dispatch_design():
    """get_dispatch_lib_path() returns None for a design with no DispatchTime[T] params."""
    d = CompilableDesign(_gemm_gen())
    assert d.get_dispatch_lib_path() is None


@pytest.mark.parametrize("dtype", [int, bool, float, str, np.float32, np.bool_])
def test_dispatch_time_rejects_unsupported_types_at_construction(dtype):
    def gen(*, scale: DispatchTime[dtype]):
        pass

    with pytest.raises(TypeError, match="Unsupported DispatchTime.*NumPy integer"):
        CompilableDesign(gen)


@pytest.mark.parametrize(
    "dtype",
    [
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intc,
        np.uintp,
        np.longlong,
    ],
)
def test_dispatch_time_accepts_runtime_integer_types(dtype):
    def gen(*, scale: DispatchTime[dtype]):
        pass

    assert CompilableDesign(gen).dispatch_param_types == [dtype]
