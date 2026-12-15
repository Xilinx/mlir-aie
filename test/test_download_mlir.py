# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# RUN: %pytest %s

"""Where utils/mlir_aie_wheels/scripts/download_mlir.{py,sh} fetch the MLIR wheel from."""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "utils" / "mlir_aie_wheels" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import download_mlir as dm  # noqa: E402

VERSION = "24.0.0.2026010100+0123abcd"
DISTRO = "https://example.invalid/mlir-distro"
NO_ASSERT = "https://example.invalid/mlir-distro-no-assert"


def _fake_wheel(directory, distribution):
    name = (
        f"{distribution.replace('-', '_')}-{VERSION}-py3-none-manylinux_2_28_x86_64.whl"
    )
    with zipfile.ZipFile(directory / name, "w") as z:
        z.writestr("placeholder", "")
    return name


@pytest.fixture
def pip_calls(monkeypatch, tmp_path):
    """Record each pip call with the PIP_FIND_LINKS it sees; a download leaves a wheel."""
    calls = []

    def run(cmd, env=None):
        cmd = [str(c) for c in cmd]
        links = (env if env is not None else os.environ).get("PIP_FIND_LINKS")
        calls.append(("download" if "download" in cmd else cmd[3], links))
        if "download" in cmd:
            _fake_wheel(tmp_path, cmd[-1].split("==")[0])

    monkeypatch.setattr(dm, "_run", run)
    monkeypatch.setenv("PIP_FIND_LINKS", DISTRO)
    monkeypatch.setenv("CIBW_ARCHS", "x86_64")
    monkeypatch.delenv("MLIR_FIND_LINKS", raising=False)
    return calls


def test_mlir_wheel_comes_from_mlir_find_links(pip_calls, monkeypatch, tmp_path):
    monkeypatch.setenv("MLIR_FIND_LINKS", NO_ASSERT)
    dm._install_native_tools(VERSION)
    dm._download_wheel(tmp_path, "mlir", VERSION, [])
    assert pip_calls == [("install", DISTRO), ("download", NO_ASSERT)]


def test_without_mlir_find_links_both_use_pip_find_links(pip_calls, tmp_path):
    dm._install_native_tools(VERSION)
    dm._download_wheel(tmp_path, "mlir", VERSION, [])
    assert pip_calls == [("install", DISTRO), ("download", DISTRO)]


@pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("unzip") is None or os.name == "nt",
    reason="needs bash and unzip",
)
@pytest.mark.parametrize("mlir_find_links", [NO_ASSERT, None])
def test_shell_script(tmp_path, mlir_find_links):
    # A clone-llvm.sh for the version, and a pip that logs its PIP_FIND_LINKS
    # and leaves a wheel for a download.
    src = tmp_path / "src"
    (src / "utils").mkdir(parents=True)
    clone = src / "utils" / "clone-llvm.sh"
    clone.write_text(f"#!/bin/sh\necho {VERSION}\n")
    clone.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "pip.log"
    pip = bin_dir / "pip"
    pip.write_text(
        "#!/bin/sh\n"
        f'echo "$1 $PIP_FIND_LINKS" >> {log}\n'
        'if [ "$1" = "-q" ] && [ "$2" = "download" ]; then\n'
        f'  {sys.executable} -c "import sys, zipfile; '
        "zipfile.ZipFile(sys.argv[1], 'w').writestr('placeholder', '')\" "
        f'"mlir-{VERSION}-py3-none-manylinux_2_28_x86_64.whl"\n'
        "fi\n"
    )
    pip.chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()
    env = dict(
        os.environ,
        PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        MLIR_AIE_SOURCE_DIR=str(src),
        PIP_FIND_LINKS=DISTRO,
        CIBW_ARCHS="x86_64",
        ENABLE_RTTI="ON",
    )
    env.pop("MLIR_FIND_LINKS", None)
    if mlir_find_links:
        env["MLIR_FIND_LINKS"] = mlir_find_links
    subprocess.run(
        ["bash", str(SCRIPTS / "download_mlir.sh")],
        cwd=work,
        env=env,
        check=True,
        capture_output=True,
    )
    assert log.read_text().splitlines() == [
        f"install {DISTRO}",
        f"-q {mlir_find_links or DISTRO}",
    ]
