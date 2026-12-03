# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# RUN: %pytest %s
"""Compiler-only integration tests using real MLIR and the host C++ compiler."""

import json
import os
import shutil
import time
from pathlib import Path

import aie.utils.configure as configure
import numpy as np
import pytest
from aie.dialects.aiex import npu_address_patch
from aie.ir import Context, Module
from aie.iron import Program, Runtime
from aie.iron.device import NPU2Col1
from aie.utils.compile import utils as compile_utils
from aie.utils.compile.jit import _manifest
from aie.utils.compile.jit._dispatch_bridge import DispatchBridge
from aie.utils.compile.jit._dispatch_compile import (
    DispatchCompileError,
    _check_runtime_sequence_abi,
    compile_dispatch_bridge,
)
from aie.utils.compile.jit.compilabledesign import CompilableDesign
from aie.utils.compile.jit.markers import CompileTime, DispatchTime, In
from aie.utils.compile.utils import (
    KERNEL_PROFILE_NAME,
    _run_aiecc,
    compile_external_kernels,
)


@pytest.mark.skipif(shutil.which("xclbinutil") is None, reason="xclbinutil")
@pytest.mark.skipif(not os.path.isdir(configure.peano_install_dir), reason="Peano")
@pytest.mark.parametrize("emit_shim", [False, True])
def test_compile_mlir_module_writes_cpp_beside_device_outputs(tmp_path, emit_shim):
    cpp = tmp_path / "dispatch_gen.cpp"
    xclbin = tmp_path / "design.xclbin"
    compile_utils.compile_mlir_module(
        _source(arg_idx=5),
        xclbin_path=xclbin,
        work_dir=tmp_path,
        npu_cpp_path=cpp,
        npu_cpp_emit_dispatch_shim=emit_shim,
        fold_ddr_addr_offset=False,
        options=["--get=npu_lowered.mlir"],
    )
    assert xclbin.stat().st_size > 0
    assert (tmp_path / "npu_lowered.mlir").is_file()
    assert ("AIE_DISPATCH_EXPORT" in cpp.read_text()) == emit_shim
    if emit_shim:
        path = compile_dispatch_bridge(tmp_path, ["param", "n"], [np.int32, np.uintp])
        patches = _words(DispatchBridge(path, ["param", "n"]), 1)[4:].reshape(1, 12)
        # Unfolded, the patch for buffer 5 carries its offset alone.
        np.testing.assert_array_equal(patches[:, 10], 16)


def _write32_source(device="npu1_1col", *, runtime_value=False):
    """A write32 sequence with either a constant or a runtime scalar value."""
    arguments = "%value: i32" if runtime_value else ""
    value = "" if runtime_value else "%value = arith.constant 17 : i32"
    return f"""module {{
      aie.device({device}) {{
        aie.runtime_sequence @seq({arguments}) {{
          %address = arith.constant 256 : i32
          {value}
          aiex.npu.write32(%address, %value) : i32, i32
        }}
      }}
    }}"""


@pytest.mark.skipif(shutil.which("xclbinutil") is None, reason="xclbinutil")
@pytest.mark.skipif(not os.path.isdir(configure.peano_install_dir), reason="Peano")
@pytest.mark.parametrize("runtime_value", [False, True])
def test_compilabledesign_compile_exposes_npu_cpp_path(tmp_path, runtime_value):
    """A plain (non-DispatchTime[T]) design can request the C++ builder
    directly through CompilableDesign.compile(), not only through
    compile_mlir_module(); its output matches a direct aiecc invocation."""
    mlir_path = tmp_path / "design.mlir"
    mlir_path.write_text(_write32_source(runtime_value=runtime_value))

    reference_dir = tmp_path / "reference"
    reference_dir.mkdir()
    _run_aiecc(
        str(mlir_path),
        [
            "--get-npu-cpp",
            f"--npu-cpp-name={reference_dir / 'ref.cpp'}",
            f"--output-dir={reference_dir}",
            f"--tmpdir={reference_dir / 'work'}",
        ],
    )

    design = CompilableDesign(mlir_path)
    xclbin = tmp_path / "design.xclbin"
    insts = None if runtime_value else tmp_path / "insts.bin"
    cpp = tmp_path / "design.cpp"
    assert design.compile(xclbin_path=xclbin, inst_path=insts, npu_cpp_path=cpp) == (
        xclbin,
        insts,
    )

    assert xclbin.stat().st_size > 0
    if insts is not None:
        assert insts.stat().st_size > 0
    else:
        assert not list(tmp_path.rglob("insts*.bin"))
    assert cpp.read_text() == (reference_dir / "ref.cpp").read_text()


def _patch_bar_then_baz(
    *, bar: DispatchTime[np.int32] = 3, baz: DispatchTime[np.int32] = 7
):
    def sequence(baz_value, bar_value):
        npu_address_patch(addr=119300, arg_idx=0, arg_plus=bar_value)
        npu_address_patch(addr=119304, arg_idx=0, arg_plus=baz_value)

    return Program(NPU2Col1(), Runtime(sequence, [baz, bar])).resolve_program()


@pytest.mark.parametrize("bound", [{}, {"bar": 3}, {"baz": 7}])
def test_reordered_parameters_reach_generated_instructions(
    tmp_path, npu2_device, bound
):
    design = CompilableDesign(_patch_bar_then_baz).specialize(**bound)
    _generate_cpp(tmp_path, str(design.generate_mlir()), fold=False)
    library = compile_dispatch_bridge(
        tmp_path, design.dispatch_params, design.dispatch_param_types
    )
    bridge = DispatchBridge(library, design.dispatch_params)
    for values in ({}, {name: 11 + i for i, name in enumerate(design.dispatch_params)}):
        _, scalars = design.split_runtime_args((), values)
        words = bridge.generate(scalars)
        expected = {"bar": 3, "baz": 7, **values}
        patches = words[4:].reshape(2, 12)
        np.testing.assert_array_equal(
            patches[:, 10], [expected["bar"], expected["baz"]]
        )


def test_the_bridge_build_time_joins_the_kernel_profile(tmp_path, npu2_device):
    design = CompilableDesign(_patch_bar_then_baz)
    _generate_cpp(tmp_path, str(design.generate_mlir()), fold=False)
    compile_external_kernels([], tmp_path, "aie2p")
    kernels = json.loads((tmp_path / KERNEL_PROFILE_NAME).read_text())
    compile_dispatch_bridge(
        tmp_path, design.dispatch_params, design.dispatch_param_types
    )
    profile = json.loads((tmp_path / KERNEL_PROFILE_NAME).read_text())
    assert profile.pop("dispatch_bridge_s") > 0
    assert profile == kernels


@pytest.mark.parametrize("add", [False, True])
def test_a_bridge_build_replaces_an_earlier_build_s_seconds(tmp_path, npu2_device, add):
    """With no external kernels to rewrite the profile, a rebuild's first bridge replaces the stale seconds; a later entry's adds."""
    design = CompilableDesign(_patch_bar_then_baz)
    _generate_cpp(tmp_path, str(design.generate_mlir()), fold=False)
    stale = 1e6
    (tmp_path / KERNEL_PROFILE_NAME).write_text(
        json.dumps({"dispatch_bridge_s": stale})
    )
    compile_dispatch_bridge(
        tmp_path, design.dispatch_params, design.dispatch_param_types, add=add
    )
    seconds = json.loads((tmp_path / KERNEL_PROFILE_NAME).read_text())
    assert (seconds["dispatch_bridge_s"] > stale) == add


@pytest.mark.parametrize("compile_kwargs", [{}, {"bound": 8}])
def test_defaulted_compile_param_does_not_consume_dispatch_argument(compile_kwargs):
    def generator(
        a: In,
        bound: CompileTime[int] = 4,
        *,
        scale: DispatchTime[np.int32] = 1,  # pyright: ignore[reportArgumentType]
    ):
        pass

    design = CompilableDesign(generator, compile_kwargs=compile_kwargs)
    tensor = object()
    tensors, scalars = design.split_runtime_args((tensor,), {"scale": 7})
    assert tensors == [tensor]
    assert scalars == {"scale": 7}


def _source(offset=0, *, arg_idx=0, device="npu1_1col"):
    buffers = ", ".join(f"%a{i}: memref<8xi32>" for i in range(arg_idx + 1))
    return f"""module {{
      aie.device({device}) {{
        aie.runtime_sequence @seq({buffers}, %param: i32, %n: index) {{
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          scf.for %i = %c0 to %n step %c1 {{
            aiex.npu.address_patch(%param : i32) {{addr = {119300 + offset} : ui32, arg_idx = {arg_idx} : i32}}
          }}
        }}
      }}
    }}"""


def _generate_cpp(kernel_dir, source, *, fold=True):
    mlir_path = kernel_dir / "aie.mlir"
    mlir_path.write_text(source)
    _run_aiecc(
        str(mlir_path),
        [
            "--get-npu-cpp",
            f"--npu-cpp-name={kernel_dir / 'dispatch_gen.cpp'}",
            "--npu-cpp-emit-dispatch-shim",
            "--get=npu_lowered.mlir",
            f"--output-dir={kernel_dir}",
            f"--tmpdir={kernel_dir / 'aiecc.prj'}",
            f"--fold-ddr-addr-offset={'true' if fold else 'false'}",
        ],
    )


def _compile(kernel_dir, source=None, *, fold=True):
    _generate_cpp(kernel_dir, _source() if source is None else source, fold=fold)
    return compile_dispatch_bridge(kernel_dir, ["param", "n"], [np.int32, np.uintp])


def _words(bridge, n=2):
    return bridge.generate({"param": 16, "n": n})


def test_generated_bridge_matches_static_binary(tmp_path):
    path = _compile(tmp_path)
    bridge = DispatchBridge(path, ["param", "n"])
    first = _words(bridge, 1)
    larger = _words(bridge, 3)
    assert larger.size > first.size > 0
    for n, words in [(1, first), (3, larger)]:
        static = (
            _source()
            .replace(
                "%a0: memref<8xi32>, %param: i32, %n: index",
                "%a0: memref<8xi32>",
            )
            .replace(
                "%c0 =",
                f"%param = arith.constant 16 : i32\n%n = arith.constant {n} : index\n%c0 =",
            )
        )
        static_dir = tmp_path / f"static-{n}"
        static_dir.mkdir()
        mlir_path = static_dir / "aie.mlir"
        mlir_path.write_text(static)
        binary_path = static_dir / "insts.bin"
        _run_aiecc(
            str(mlir_path),
            [
                "--get-npu-insts",
                f"--npu-insts-name={binary_path}",
                f"--output-dir={static_dir}",
                f"--tmpdir={static_dir / 'aiecc.prj'}",
            ],
        )
        np.testing.assert_array_equal(words, np.fromfile(binary_path, dtype="<u4"))


def test_rebuild_preserves_loaded_and_unloaded_generations(tmp_path):
    old_path = _compile(tmp_path)
    old_bridge = DispatchBridge(old_path, ["param", "n"])
    old_words = _words(old_bridge)
    new_path = _compile(tmp_path, _source(offset=4))
    assert old_path != new_path
    assert old_path.name == f"dispatch-{_manifest._digest(old_path)}{old_path.suffix}"
    new_bridge = DispatchBridge(new_path, ["param", "n"])
    assert not np.array_equal(old_words, _words(new_bridge))
    np.testing.assert_array_equal(old_words, _words(old_bridge))
    np.testing.assert_array_equal(
        old_words, _words(DispatchBridge(old_path, ["param", "n"]))
    )
    assert not list(tmp_path.glob("dispatch.staging.*"))


def test_identical_rebuild_does_not_replace_mapped_generation(tmp_path):
    path = _compile(tmp_path)
    bridge = DispatchBridge(path, ["param", "n"])
    before = path.stat()
    if os.name == "nt":
        time.sleep(1.1)  # Cross the PE timestamp's one-second resolution.
    assert _compile(tmp_path) == path
    after = path.stat()
    assert (before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)
    assert _words(bridge).size > 0
    assert not list(tmp_path.glob("dispatch.staging.*"))


def test_failed_link_leaves_no_staging(tmp_path):
    """A link that fails once the source has compiled takes its staging
    directory with it, along with whatever it wrote there: on Windows, the
    .lib and .exp beside the DLL."""
    path = _compile(tmp_path)
    before = path.read_bytes()
    with (tmp_path / "dispatch_gen.cpp").open("a") as source:
        source.write(
            '\nextern "C" __attribute__((visibility("hidden"))) int aie_missing();\n'
            'extern "C" int aie_use_missing() { return aie_missing(); }\n'
        )
    with pytest.raises(DispatchCompileError, match="aie_missing"):
        compile_dispatch_bridge(tmp_path, ["param", "n"], [np.int32, np.uintp])
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("dispatch.staging.*"))


def test_compile_failure_preserves_loaded_generation(tmp_path):
    path = _compile(tmp_path)
    bridge = DispatchBridge(path, ["param", "n"])
    expected = _words(bridge)
    with (tmp_path / "dispatch_gen.cpp").open("a") as source:
        source.write("\n#error deliberate compile failure\n")
    with pytest.raises(DispatchCompileError, match="host C\\+\\+ compile failed"):
        compile_dispatch_bridge(tmp_path, ["param", "n"], [np.int32, np.uintp])
    np.testing.assert_array_equal(expected, _words(bridge))
    assert not list(tmp_path.glob("dispatch.staging.*"))


def test_abi_failure_preserves_loaded_generation(tmp_path):
    path = _compile(tmp_path)
    bridge = DispatchBridge(path, ["param", "n"])
    expected = _words(bridge)
    with pytest.raises(DispatchCompileError, match="declared as int32"):
        _compile(
            tmp_path,
            _source()
            .replace("%param: i32", "%param: i64")
            .replace("%param : i32", "%param : i64"),
        )
    np.testing.assert_array_equal(expected, _words(bridge))
    assert not list(tmp_path.glob("dispatch.staging.*"))


@pytest.mark.parametrize("device", ["npu1_1col", "npu2"])
@pytest.mark.parametrize("arg_idx", [0, 4, 5, 6])
def test_fold_ddr_addr_offset_reaches_translation(tmp_path, device, arg_idx):
    source = _source(arg_idx=arg_idx, device=device)
    folded = DispatchBridge(_compile(tmp_path, source, fold=True), ["param", "n"])
    unfolded = DispatchBridge(_compile(tmp_path, source, fold=False), ["param", "n"])
    for n in (1, 3):
        folded_words, unfolded_words = _words(folded, n), _words(unfolded, n)
        # Four header words, then 12-word DDR patches: argidx at 8, argplus at 10.
        patches = unfolded_words[4:].reshape(n, 12)
        np.testing.assert_array_equal(patches[:, 8], arg_idx)
        np.testing.assert_array_equal(patches[:, 10], 16)
        np.testing.assert_array_equal(patches[:, 11], 0)
        expected = unfolded_words.copy()
        # Firmware translates buffers 0..4; only later buffers need folding.
        if arg_idx >= 5:
            expected[4:].reshape(n, 12)[:, 10] += np.uint32(0x80000000)
        np.testing.assert_array_equal(folded_words, expected)


@pytest.mark.skipif(not os.path.isdir(configure.peano_install_dir), reason="Peano")
@pytest.mark.parametrize("device", ["npu1_1col", "npu2"])
@pytest.mark.parametrize("arg_idx", [4, 5])
@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("override", [None, False, True])
def test_insts_only_backend_patch_semantics(
    tmp_path, monkeypatch, npu2_device, device, arg_idx, fold, override
):
    monkeypatch.setattr(
        CompilableDesign, "_resolve_fold_ddr_addr_offset", staticmethod(lambda: fold)
    )
    source = (
        _source(arg_idx=arg_idx, device=device)
        .replace(", %param: i32, %n: index", "")
        .replace(
            "%c0 =",
            "%param = arith.constant 16 : i32\n" "%n = arith.constant 1 : index\n%c0 =",
        )
    )
    mlir = tmp_path / "input.mlir"
    mlir.write_text(source)
    flags = (
        [] if override is None else [f"--fold-ddr-addr-offset={str(override).lower()}"]
    )
    _, insts = CompilableDesign(
        mlir, insts_only=True, use_cache=False, aiecc_flags=flags
    ).compile(inst_path=tmp_path / "insts.bin")
    words = np.fromfile(insts, dtype="<u4")
    assert words.size == 16
    patch = words[4:]
    assert patch[0] == 0x81 and patch[1] == 48
    assert patch[8] == arg_idx and patch[9] == 0
    effective_fold = fold if override is None else override
    assert patch[10] == 16 + (0x80000000 if effective_fold and arg_idx >= 5 else 0)
    assert patch[11] == 0


def test_aiecc_lowers_dynamic_dma_tasks(tmp_path):
    source = (
        Path(__file__).parents[1] / "Targets/NPU/aie_npu_to_cpp_rolled_loop.mlir"
    ).read_text()
    _generate_cpp(tmp_path, source)
    path = compile_dispatch_bridge(tmp_path, ["n"], [np.uintp])
    lowered = (tmp_path / "npu_lowered.mlir").read_text()
    assert "dma_configure_task" not in lowered
    assert "aiex.npu.blockwrite_values" in lowered
    assert "scf.for" in lowered
    bridge = DispatchBridge(path, ["n"])
    assert bridge.generate({"n": 3}).size > bridge.generate({"n": 1}).size


@pytest.mark.parametrize("missing", ["dispatch_gen.cpp", "npu_lowered.mlir"])
def test_bridge_requires_compiler_outputs(tmp_path, missing):
    for name in ("dispatch_gen.cpp", "npu_lowered.mlir"):
        if name != missing:
            (tmp_path / name).write_text("")
    with pytest.raises(DispatchCompileError, match="expected aiecc"):
        compile_dispatch_bridge(tmp_path, ["n"], [np.uintp])


def test_python_bridge_rejects_unprovided_pdi_resources():
    with Context():
        module = Module.parse(
            "module { aie.device(npu2) { aie.runtime_sequence @seq(%n: index) "
            "{ aiex.npu.load_pdi {id = 1 : i32} } } }"
        )
        with pytest.raises(DispatchCompileError, match="cannot supply load_pdi"):
            _check_runtime_sequence_abi(module, ["n"], [np.uintp])


@pytest.mark.parametrize("count", [0, 2])
def test_exactly_one_runtime_sequence_required(count):
    sequences = "\n".join(
        f"aie.runtime_sequence @seq{i}(%n: index) {{}}" for i in range(count)
    )
    with Context():
        module = Module.parse(f"module {{ aie.device(npu1_1col) {{ {sequences} }} }}")
        with pytest.raises(DispatchCompileError, match="exactly one runtime_sequence"):
            _check_runtime_sequence_abi(module, ["n"], [np.uintp])


def test_an_entry_s_runtime_sequence_is_the_one_checked():
    """Of a Program's several entries, the named entry's sequence is the one whose ABI is checked."""
    with Context():
        module = Module.parse(
            "module { aie.device(npu2_1col) @main { "
            "aie.runtime_sequence @first(%n: index) {} "
            "aie.runtime_sequence @second(%m: i32) {} } }"
        )
        _check_runtime_sequence_abi(module, ["n"], [np.uintp], "main:first")
        _check_runtime_sequence_abi(module, ["m"], [np.int32], "main:second")
        with pytest.raises(DispatchCompileError, match="parameter 'n' is declared"):
            _check_runtime_sequence_abi(module, ["n"], [np.uintp], "main:second")
        with pytest.raises(DispatchCompileError, match="names 0 runtime_sequences"):
            _check_runtime_sequence_abi(module, ["n"], [np.uintp], "main:third")


def _two_entries(*, scale: DispatchTime[np.int32] = 3):
    """Two entries, each patching its own address by ``scale``, one argument list."""

    def first(buffer, scale_value):
        npu_address_patch(addr=119300, arg_idx=0, arg_plus=scale_value)

    def second(buffer, scale_value):
        npu_address_patch(addr=119304, arg_idx=0, arg_plus=scale_value)

    types = [np.ndarray[(8,), np.dtype[np.int32]], scale]
    entries = [
        Runtime(first, types, name="first"),
        Runtime(second, types, name="second"),
    ]
    return Program(NPU2Col1(), entries).resolve_program()


@pytest.mark.skipif(shutil.which("xclbinutil") is None, reason="xclbinutil")
@pytest.mark.skipif(not os.path.isdir(configure.peano_install_dir), reason="Peano")
def test_each_entry_of_a_dispatch_design_has_its_own_bridge(npu2_device):
    """A Program with two entries and a DispatchTime[T] parameter builds one bridge an entry, each generating its own sequence, the first the design's."""
    design = CompilableDesign(_two_entries, use_cache=False)
    design.compile()
    assert design.entries == ("main:first", "main:second")
    libraries = [design.entry_dispatch_lib_path(e) for e in ("first", "second")]
    assert libraries[0] != libraries[1]
    assert design.get_dispatch_lib_path() == libraries[0]
    for library, address in zip(libraries, (119300, 119304)):
        bridge = DispatchBridge(library, design.dispatch_params)
        patch = bridge.generate({"scale": 11})[4:].reshape(1, 12)
        assert patch[0, 10] == 11
        assert address in patch[0]
    again = CompilableDesign(_two_entries)
    again.compile()
    again.compile()
    assert again.entry_dispatch_lib_path("second").is_file()


@pytest.mark.parametrize("scalar_type", ["f32", "i7", "vector<4xi32>"])
def test_unsupported_runtime_scalar_rejected(scalar_type):
    with Context():
        module = Module.parse(
            f"module {{ aie.device(npu1_1col) {{ aie.runtime_sequence @seq(%p: {scalar_type}) {{}} }} }}"
        )
        with pytest.raises(DispatchCompileError, match="Unsupported dispatch scalar"):
            _check_runtime_sequence_abi(module, ["p"], [np.int32])


@pytest.mark.parametrize(
    "arguments,names,types",
    [
        ("%a: memref<8xi32>", [], []),
        ("%a: memref<*xi32>, %p: i32", ["p"], [np.int32]),
        ("%p: i32, %a: memref<8xi32>, %n: index", ["p", "n"], [np.int32, np.uintp]),
        ("%p: i32, %n: index", ["p", "n"], [np.int32, np.uintp]),
    ],
)
def test_scalar_and_memref_argument_order(arguments, names, types):
    with Context():
        module = Module.parse(
            f"module {{ aie.device(npu1_1col) {{ aie.runtime_sequence @seq({arguments}) {{}} }} }}"
        )
        _check_runtime_sequence_abi(module, names, types)
