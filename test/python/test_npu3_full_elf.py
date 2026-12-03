# test_npu3_full_elf.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# RUN: %pytest %s
"""npu3 (AIE4) designs compile to, and dispatch as, a full ELF.

aiecc is faked, so none of this needs AIE4 hardware, an AIE4 Peano or aiebu.
"""

import json
from pathlib import Path

import pytest

import aie.utils.compile.jit.compilabledesign as compilabledesign_module
from aie.extras.context import mlir_mod_ctx
from aie.ir import StringAttr
from aie.iron import Program, Runtime
from aie.iron.device import NPU1Col1, NPU2Col1, NPU3Col1
from aie.utils import get_current_device
from aie.utils.compile.jit.compilabledesign import CompilableDesign
from aie.utils.hostruntime import set_current_device
from aie.utils.jit import jit
from aie.utils.npukernel import NPUKernel


@pytest.fixture(autouse=True)
def bound_device():
    """Bind a device for each test, so none opens the NPU to find one."""
    with set_current_device(NPU3Col1()):
        yield


def _design(tmp_path, device, **kwargs):
    mlir_path = tmp_path / "design.mlir"
    mlir_path.write_text(f"module {{ aie.device({device}) @main {{}} }}")
    return CompilableDesign(mlir_path, **kwargs)


@pytest.mark.parametrize(
    "device, inferred",
    [("npu1_1col", False), ("npu2_1col", False), ("npu3_1col", True), ("npu3", True)],
)
def test_aie4_device_implies_full_elf(tmp_path, device, inferred):
    design = _design(tmp_path, device)

    assert design._infer_full_elf() is inferred
    assert design.full_elf is inferred


def test_iron_jit_infers_full_elf_for_npu3():
    @jit
    def generate():
        return Program(NPU3Col1(), Runtime(lambda: None, [])).resolve_program()

    mlir = generate.as_mlir()

    assert generate.compilable.full_elf is True
    assert "aie.device(npu3_1col)" in mlir


def _fake_aiecc(monkeypatch, calls):
    """Fake aiecc to write the requested outputs.

    A full ELF comes with the config of an AIE4 entry ``main``.
    """

    def fake_compile_mlir_module(**kwargs):
        calls.append(kwargs)
        if kwargs.get("full_elf_path") is None:
            for key in ("xclbin_path", "insts_path"):
                if kwargs.get(key) is not None:
                    Path(kwargs[key]).touch()
            return
        Path(kwargs["full_elf_path"]).touch()
        (Path(kwargs["work_dir"]) / "full_elf_config.json").write_text(
            json.dumps(
                {"xrt-kernels": [{"name": "main", "instance": [{"id": "sequence"}]}]}
            )
        )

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


def test_npu3_full_elf_builds(tmp_path, monkeypatch):
    calls = []
    _fake_aiecc(monkeypatch, calls)
    design = _design(tmp_path, "npu3_1col", full_elf=True)

    elf, insts = design.compile(full_elf_path=tmp_path / "design.elf")

    assert (elf, insts) == (tmp_path / "design.elf", None)
    assert [call["full_elf_path"] for call in calls] == [tmp_path / "design.elf"]
    assert "xclbin_path" not in calls[0] and "insts_path" not in calls[0]
    assert design._full_elf_kernel_name == "main:sequence"


def test_npu3_design_builds_a_full_elf_unasked(tmp_path, monkeypatch):
    calls = []
    _fake_aiecc(monkeypatch, calls)
    monkeypatch.setattr(compilabledesign_module, "NPU_CACHE_HOME", tmp_path / "cache")
    design = _design(tmp_path, "npu3_1col")

    elf, insts = design.compile()

    assert insts is None and elf.name == "design.elf"
    assert [call["full_elf_path"] for call in calls] == [elf]
    assert design.full_elf is True
    assert design._full_elf_kernel_name == "main:sequence"


def test_npu3_rejects_xclbin_outputs_before_aiecc(tmp_path, monkeypatch):
    monkeypatch.setattr(
        compilabledesign_module,
        "compile_mlir_module",
        lambda **kwargs: pytest.fail("aiecc ran"),
    )
    design = _design(tmp_path, "npu3_1col")
    design.generate_mlir()

    with pytest.raises(ValueError, match="AIE4 device requires full-ELF compilation"):
        design.compile(
            xclbin_path=tmp_path / "design.xclbin",
            inst_path=tmp_path / "insts.bin",
        )


def test_npu3_rejects_insts_only_before_aiecc(tmp_path, monkeypatch):
    monkeypatch.setattr(
        compilabledesign_module,
        "compile_mlir_module",
        lambda **kwargs: pytest.fail("aiecc ran"),
    )
    design = _design(tmp_path, "npu3_1col", insts_only=True)

    with pytest.raises(ValueError, match="AIE4 device requires full-ELF compilation"):
        design.compile(inst_path=tmp_path / "insts.bin")


@pytest.mark.parametrize(
    "kwargs, compile_kwargs",
    [({"insts_only": True}, {}), ({}, {"image": "image.mlir"})],
)
def test_npu3_rejects_insts_only_after_generation(
    tmp_path, monkeypatch, kwargs, compile_kwargs
):
    monkeypatch.setattr(
        compilabledesign_module,
        "compile_mlir_module",
        lambda **kwargs: pytest.fail("aiecc ran"),
    )
    design = _design(tmp_path, "npu3_1col", **kwargs)
    design.generate_mlir()

    with pytest.raises(ValueError, match="AIE4 device requires full-ELF compilation"):
        design.compile(**compile_kwargs)


@pytest.mark.parametrize(
    "design_kwargs, compile_kwargs",
    [
        ({"full_elf": True}, {}),
        ({}, {"full_elf_path": "design.elf"}),
    ],
)
def test_npu3_explicit_full_elf_rejects_other_outputs(
    tmp_path, monkeypatch, design_kwargs, compile_kwargs
):
    monkeypatch.setattr(
        compilabledesign_module,
        "compile_mlir_module",
        lambda **kwargs: pytest.fail("aiecc ran"),
    )
    design = _design(tmp_path, "npu3_1col", **design_kwargs)
    compile_kwargs = {
        k: tmp_path / v if isinstance(v, str) else v for k, v in compile_kwargs.items()
    }

    with pytest.raises(ValueError, match="AIE4 device requires full-ELF compilation"):
        design.compile(
            xclbin_path=tmp_path / "design.xclbin",
            inst_path=tmp_path / "insts.bin",
            **compile_kwargs,
        )


def _current_device_design(**kwargs):
    def generate():
        device = get_current_device(probe_runtime=False)
        return Program(device, Runtime(lambda: None, [])).resolve_program()

    return CompilableDesign(generate, **kwargs)


@pytest.mark.parametrize("device", [NPU2Col1, NPU1Col1])
def test_retargeted_design_drops_inferred_full_elf(tmp_path, monkeypatch, device):
    calls = []
    _fake_aiecc(monkeypatch, calls)
    design = _current_device_design(use_cache=False)
    design.generate_mlir()
    assert design.full_elf is True

    with set_current_device(device()):
        result = design.compile(
            xclbin_path=tmp_path / "design.xclbin",
            inst_path=tmp_path / "insts.bin",
        )

    assert result == (tmp_path / "design.xclbin", tmp_path / "insts.bin")
    assert [call.get("full_elf_path") for call in calls] == [None]
    assert design.full_elf is False

    design.generate_mlir()
    assert design.full_elf is True


def test_retargeted_design_caches_an_xclbin(tmp_path, monkeypatch):
    calls = []
    _fake_aiecc(monkeypatch, calls)
    monkeypatch.setattr(compilabledesign_module, "NPU_CACHE_HOME", tmp_path / "cache")
    design = _current_device_design()
    design.compile()
    assert design.full_elf is True

    with set_current_device(NPU2Col1()):
        xclbin, insts = design.compile()

    assert (xclbin.name, insts.name) == ("final.xclbin", "insts.bin")
    assert [call.get("full_elf_path") for call in calls][1:] == [None]
    assert design.full_elf is False


def test_retargeting_keeps_a_requested_full_elf(tmp_path, monkeypatch):
    calls = []
    _fake_aiecc(monkeypatch, calls)
    monkeypatch.setattr(compilabledesign_module, "NPU_CACHE_HOME", tmp_path / "cache")
    design = _current_device_design(full_elf=True)
    design.generate_mlir()

    with set_current_device(NPU2Col1()):
        elf, insts = design.compile()

    assert insts is None and elf.name == "design.elf"
    assert design.full_elf is True


def test_multi_configuration_message_names_no_device(tmp_path):
    mlir_path = tmp_path / "design.mlir"
    mlir_path.write_text(
        "module attributes {iron.configuration_count = 2 : i32, "
        'iron.entry = "a:sequence"} '
        "{ aie.device(npu2_1col) @a {} aie.device(npu2_1col) @b {} }"
    )
    design = CompilableDesign(mlir_path)
    design.generate_mlir()

    with pytest.raises(ValueError, match="more than one configuration") as error:
        design.compile(
            xclbin_path=tmp_path / "design.xclbin",
            inst_path=tmp_path / "insts.bin",
        )
    assert "AIE4" not in str(error.value)


def test_npu2_design_stays_on_the_xclbin_path(tmp_path):
    design = _design(tmp_path, "npu2_1col")
    design.generate_mlir()

    assert design.full_elf is False
    assert design._generated_for(full_elf=False).requires_full_elf is False


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"elf_path": "design.elf"}, "main:sequence"),
        ({"elf_path": "design.elf", "kernel_name": "dev:seq"}, "dev:seq"),
        ({"xclbin_path": "final.xclbin", "insts_path": "insts.bin"}, "MLIR_AIE"),
        (
            {
                "xclbin_path": "final.xclbin",
                "insts_path": "insts.bin",
                "kernel_name": "K",
            },
            "K",
        ),
        ({"xclbin_path": "final.xclbin", "kernel_name": None}, None),
    ],
)
def test_npu_kernel_default_name(kwargs, name):
    assert NPUKernel(**kwargs).kernel_name == name


def test_npu_kernel_default_name_matches_iron():
    """The full-ELF default names the device and sequence an IRON Program emits."""
    with mlir_mod_ctx():
        module = Program(NPU3Col1(), Runtime(lambda: None, [])).resolve_program()
        (device,) = module.body.operations
        sequence, _end = device.regions[0].blocks[0].operations
        names = [
            StringAttr(op.attributes["sym_name"]).value for op in (device, sequence)
        ]
    assert NPUKernel(elf_path="design.elf").kernel_name == ":".join(names)


@pytest.mark.parametrize("device", [NPU2Col1, NPU1Col1])
def test_serialized_design_reinfers_full_elf(tmp_path, monkeypatch, device):
    calls = []
    _fake_aiecc(monkeypatch, calls)
    design = _current_device_design(use_cache=False)
    design.generate_mlir()
    assert design.full_elf is True

    restored = CompilableDesign.from_json(
        design.to_json(), generator=design.mlir_generator
    )
    assert restored.full_elf is False

    with set_current_device(device()):
        result = restored.compile(
            xclbin_path=tmp_path / "design.xclbin",
            inst_path=tmp_path / "insts.bin",
        )

    assert result == (tmp_path / "design.xclbin", tmp_path / "insts.bin")
    assert [call.get("full_elf_path") for call in calls] == [None]


def test_serialized_design_keeps_requested_full_elf(tmp_path):
    design = _current_device_design(full_elf=True)
    design.generate_mlir()

    restored = CompilableDesign.from_json(
        design.to_json(), generator=design.mlir_generator
    )

    assert restored.full_elf is True
    assert restored.full_elf_requested is True
