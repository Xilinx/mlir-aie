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
WHEEL = f"mlir-{VERSION}-py3-none-manylinux_2_28_x86_64.whl"
DISTRO = "https://example.invalid/mlir-distro"
NO_ASSERT = "https://example.invalid/mlir-distro-no-assert"

# Writes an MLIR wheel to argv[1] whose mlir/source names argv[2]. The two
# releases' wheels share a file name, so only the content tells them apart.
MAKE_WHEEL = (
    "import sys, zipfile\n"
    "with zipfile.ZipFile(sys.argv[1], 'w') as z:\n"
    "    z.writestr('mlir/source', sys.argv[2])\n"
    f"    z.writestr('mlir-{VERSION}.dist-info/RECORD', sys.argv[2])\n"
)


def _make_wheel(path, source):
    subprocess.run([sys.executable, "-c", MAKE_WHEEL, str(path), source], check=True)


@pytest.fixture
def pip_calls(monkeypatch, tmp_path):
    """Record each pip call with the PIP_FIND_LINKS it sees. A download writes
    a wheel naming that source into its --dest."""
    calls = []

    def run(cmd, env=None):
        cmd = [str(c) for c in cmd]
        links = (env if env is not None else os.environ).get("PIP_FIND_LINKS")
        calls.append(("download" if "download" in cmd else cmd[3], links))
        if "download" in cmd:
            dest = Path(cmd[cmd.index("--dest") + 1])
            _make_wheel(dest / WHEEL, links)

    monkeypatch.setattr(dm, "_run", run)
    monkeypatch.setenv("PIP_FIND_LINKS", DISTRO)
    monkeypatch.setenv("CIBW_ARCHS", "x86_64")
    monkeypatch.setenv("MLIR_AIE_WHEEL_VERSION", VERSION)
    monkeypatch.setenv("ENABLE_RTTI", "ON")
    monkeypatch.delenv("MLIR_FIND_LINKS", raising=False)
    monkeypatch.chdir(tmp_path)
    return calls


def _downloads(calls):
    return [links for verb, links in calls if verb == "download"]


def test_mlir_wheel_comes_from_mlir_find_links(pip_calls, monkeypatch, tmp_path):
    monkeypatch.setenv("MLIR_FIND_LINKS", NO_ASSERT)
    dm.main()
    assert pip_calls == [("install", DISTRO), ("download", NO_ASSERT)]
    assert (tmp_path / "mlir" / "source").read_text() == NO_ASSERT


def test_without_mlir_find_links_both_use_pip_find_links(pip_calls, tmp_path):
    dm.main()
    assert pip_calls == [("install", DISTRO), ("download", DISTRO)]
    assert (tmp_path / "mlir" / "source").read_text() == DISTRO


def test_switching_source_in_one_directory(pip_calls, monkeypatch, tmp_path):
    # A wheel already fetched from one release is not reused for the other.
    dm.main()
    monkeypatch.setenv("MLIR_FIND_LINKS", NO_ASSERT)
    dm.main()
    assert (tmp_path / "mlir" / "source").read_text() == NO_ASSERT
    monkeypatch.delenv("MLIR_FIND_LINKS")
    dm.main()
    assert (tmp_path / "mlir" / "source").read_text() == DISTRO
    # Each release's wheel is downloaded once and then reused.
    assert _downloads(pip_calls) == [DISTRO, NO_ASSERT]


@pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("unzip") is None or os.name == "nt",
    reason="needs bash and unzip",
)
def test_shell_script(tmp_path):
    # A clone-llvm.sh for the version, and a pip that logs its PIP_FIND_LINKS
    # and writes a wheel naming that source into its -d directory.
    src = tmp_path / "src"
    (src / "utils").mkdir(parents=True)
    clone = src / "utils" / "clone-llvm.sh"
    clone.write_text(f"#!/bin/sh\necho {VERSION}\n")
    clone.chmod(0o755)
    make_wheel = tmp_path / "make_wheel.py"
    make_wheel.write_text(MAKE_WHEEL)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "pip.log"
    pip = bin_dir / "pip"
    pip.write_text(
        "#!/bin/sh\n"
        f'echo "$1 $PIP_FIND_LINKS" >> {log}\n'
        '[ "$2" = download ] || exit 0\n'
        "while [ $# -gt 0 ]; do\n"
        '  if [ "$1" = -d ]; then dest=$2; fi\n'
        "  shift\n"
        "done\n"
        f'{sys.executable} {make_wheel} "$dest/{WHEEL}" "$PIP_FIND_LINKS"\n'
    )
    pip.chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()

    def run(mlir_find_links):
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
        return (work / "mlir" / "source").read_text()

    # The same directory, first from the assertions release, then switched.
    assert run(None) == DISTRO
    assert run(NO_ASSERT) == NO_ASSERT
    assert log.read_text().splitlines() == [
        f"install {DISTRO}",
        f"-q {DISTRO}",
        f"install {DISTRO}",
        f"-q {NO_ASSERT}",
    ]
