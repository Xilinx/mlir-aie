# Copyright (C) 2023-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from datetime import datetime
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from pprint import pprint
from sysconfig import get_paths

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


class bdist_wheel(_bdist_wheel):
    def finalize_options(self):
        _bdist_wheel.finalize_options(self)
        self.root_is_pure = False

    def get_tag(self):
        python, abi, plat = _bdist_wheel.get_tag(self)
        python, abi = "py3", "none"

        CIBW_ARCHS = os.environ.get("CIBW_ARCHS")
        if CIBW_ARCHS in {"arm64", "aarch64", "ARM64"}:
            if "x86_64" in plat:
                plat = plat.replace("x86_64", "aarch64")
            elif "AMD64" in plat:
                plat = plat.replace("AMD64", "aarch64")

        return python, abi, plat


def check_env(build, default=0):
    return os.environ.get(build, str(default)) in {"1", "true", "True", "ON", "YES"}


def real_compiler_path(name):
    """Resolve `name` outside ccache's masquerade directories.

    setup_ccache puts /usr/lib/ccache on PATH. Every compiler name in that
    directory is a symlink to ccache. LLVM_CCACHE_BUILD also sets a ccache
    compiler launcher. The launcher hashes the ccache binary under
    compiler_check=mtime. ccache can return an object that an earlier
    compiler built.
    """
    real_dirs = [
        d for d in os.environ.get("PATH", "").split(os.pathsep) if "ccache" not in d
    ]
    path = shutil.which(name, path=os.pathsep.join(real_dirs))
    if not path:
        raise RuntimeError(f"could not find {name} outside ccache's directories")
    return path


class CMakeExtension(Extension):
    def __init__(self, name: str, sourcedir: str = "") -> None:
        super().__init__(name, sources=[])
        self.sourcedir = os.fspath(Path(sourcedir).resolve())


def get_cross_cmake_args():
    cmake_args = {}

    CIBW_ARCHS = os.environ.get("CIBW_ARCHS")
    if CIBW_ARCHS in {"arm64", "aarch64", "ARM64"}:
        ARCH = cmake_args["LLVM_TARGETS_TO_BUILD"] = "AArch64"
    elif CIBW_ARCHS in {"x86_64", "AMD64"}:
        ARCH = cmake_args["LLVM_TARGETS_TO_BUILD"] = "X86"
    else:
        raise ValueError(f"unknown CIBW_ARCHS={CIBW_ARCHS}")
    if CIBW_ARCHS != platform.machine():
        cmake_args["CMAKE_SYSTEM_NAME"] = platform.system()

    if platform.system() == "Darwin":
        if ARCH == "AArch64":
            cmake_args["CMAKE_OSX_ARCHITECTURES"] = "arm64"
            cmake_args["LLVM_DEFAULT_TARGET_TRIPLE"] = "arm64-apple-darwin21.6.0"
            cmake_args["LLVM_HOST_TRIPLE"] = "arm64-apple-darwin21.6.0"
        elif ARCH == "X86":
            cmake_args["CMAKE_OSX_ARCHITECTURES"] = "x86_64"
            cmake_args["LLVM_DEFAULT_TARGET_TRIPLE"] = "x86_64-apple-darwin"
            cmake_args["LLVM_HOST_TRIPLE"] = "x86_64-apple-darwin"
    elif platform.system() == "Linux":
        if ARCH == "AArch64":
            cmake_args["LLVM_DEFAULT_TARGET_TRIPLE"] = "aarch64-linux-gnu"
            cmake_args["LLVM_HOST_TRIPLE"] = "aarch64-linux-gnu"
            cmake_args["CMAKE_C_COMPILER"] = real_compiler_path("aarch64-linux-gnu-gcc")
            cmake_args["CMAKE_CXX_COMPILER"] = real_compiler_path(
                "aarch64-linux-gnu-g++"
            )
            cmake_args["CMAKE_CXX_FLAGS"] = "-static-libgcc -static-libstdc++"
            # GNU ld fails to insert AArch64 long-branch veneers for the fully
            # static mlir-opt/mlir-translate binaries, causing "relocation
            # truncated to fit: R_AARCH64_CALL26" inside libstdc++.a itself.
            # lld handles arbitrarily large binaries correctly.
            #
            # A cross gcc searches the -B directories for the plain name
            # ld.lld. It searches PATH for aarch64-linux-gnu-ld.lld. The
            # lld package installs /usr/bin/ld.lld and no prefixed alias.
            # -B/usr/bin is therefore the one directory where -fuse-ld=lld
            # finds a linker.
            _LLD_LINKER_FLAGS = "-fuse-ld=lld -B/usr/bin"
            cmake_args["CMAKE_EXE_LINKER_FLAGS_INIT"] = _LLD_LINKER_FLAGS
            cmake_args["CMAKE_MODULE_LINKER_FLAGS_INIT"] = _LLD_LINKER_FLAGS
            cmake_args["CMAKE_SHARED_LINKER_FLAGS_INIT"] = _LLD_LINKER_FLAGS
            # The cross build runs tblgen on the host against this tree's
            # .td sources. tblgen embeds the TargetOpcode enum of the
            # sources that built it. A tblgen from another commit therefore
            # fails on these sources. LLVM_USE_HOST_TOOLS builds tblgen from
            # this tree, in a NATIVE subdirectory.
            cmake_args["LLVM_USE_HOST_TOOLS"] = "ON"
        elif ARCH == "X86":
            cmake_args["LLVM_DEFAULT_TARGET_TRIPLE"] = "x86_64-unknown-linux-gnu"
            cmake_args["LLVM_HOST_TRIPLE"] = "x86_64-unknown-linux-gnu"

    cmake_args["LLVM_TARGET_ARCH"] = ARCH

    return cmake_args


def get_exe_suffix():
    if platform.system() == "Windows":
        suffix = ".exe"
    else:
        suffix = ""
    return suffix


class CMakeBuild(build_ext):
    def build_extension(self, ext: CMakeExtension) -> None:
        ext_fullpath = Path.cwd() / self.get_ext_fullpath(ext.name)
        extdir = ext_fullpath.parent.resolve()
        install_dir = extdir / (
            "mlir" if check_env("ENABLE_RTTI", 1) else "mlir_no_rtti"
        )
        cfg = "Release"

        cmake_generator = os.environ.get("CMAKE_GENERATOR", "Ninja")

        cmake_args = [
            f"-G {cmake_generator}",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DLLVM_BUILD_BENCHMARKS=OFF",
            "-DLLVM_BUILD_EXAMPLES=OFF",
            "-DLLVM_BUILD_RUNTIMES=OFF",
            "-DLLVM_BUILD_TESTS=OFF",
            "-DLLVM_BUILD_UTILS=ON",
            "-DLLVM_CCACHE_BUILD=ON",
            f"-DLLVM_ENABLE_ASSERTIONS={os.getenv('ENABLE_ASSERTIONS', 'ON')}",
            # Statistics otherwise follow assertions; --mlir-pass-statistics
            # reports and the tests that check them need them either way.
            "-DLLVM_FORCE_ENABLE_STATS=ON",
            f"-DLLVM_ENABLE_RTTI={os.getenv('ENABLE_RTTI', 'ON')}",
            "-DLLVM_ENABLE_ZSTD=OFF",
            "-DLLVM_INCLUDE_BENCHMARKS=OFF",
            "-DLLVM_INCLUDE_EXAMPLES=OFF",
            "-DLLVM_INCLUDE_RUNTIMES=OFF",
            "-DLLVM_INCLUDE_TESTS=OFF",
            "-DLLVM_INCLUDE_TOOLS=ON",
            "-DLLVM_INCLUDE_UTILS=ON",
            "-DLLVM_INSTALL_UTILS=ON",
            # Maybe re-enable after the `LLVMContextCreate` thing is fixed?
            "-DMLIR_BUILD_MLIR_C_DYLIB=0",
            "-DMLIR_ENABLE_BINDINGS_PYTHON=ON",
            "-DMLIR_ENABLE_EXECUTION_ENGINE=ON",
            "-DMLIR_ENABLE_SPIRV_CPU_RUNNER=ON",
            # Strip the trailing "git" from the version suffix (e.g. ".17git").
            "-DLLVM_VERSION_SUFFIX=",
            # Disables generation of "version soname" (i.e. libFoo.so.<version>), which
            # causes pure duplication of various shlibs for Python wheels.
            "-DCMAKE_PLATFORM_NO_VERSIONED_SONAME=ON",
            f"-DCMAKE_INSTALL_PREFIX={install_dir}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}{os.sep}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DCMAKE_BUILD_TYPE={cfg}",  # not used on MSVC, but no harm
            # prevent symbol collision that leads to multiple pass registration and such
            "-DCMAKE_VISIBILITY_INLINES_HIDDEN=ON",
            "-DCMAKE_C_VISIBILITY_PRESET=hidden",
            "-DCMAKE_CXX_VISIBILITY_PRESET=hidden",
        ]
        if platform.system() == "Windows":
            cmake_args += [
                "-DCMAKE_C_COMPILER=cl",
                "-DCMAKE_CXX_COMPILER=cl",
                "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded",
                "-DCMAKE_C_FLAGS=/MT",
                "-DCMAKE_CXX_FLAGS=/MT",
                "-DLLVM_USE_CRT_MINSIZEREL=MT",
                "-DLLVM_USE_CRT_RELEASE=MT",
            ]

        # workaround for Could NOT find Python (missing: Python_INCLUDE_DIRS Development on aarch64
        if platform.system() == "Linux":
            cmake_args += [
                f"-DPython_INCLUDE_DIR={get_paths()['include']}",
            ]

        cmake_args_dict = get_cross_cmake_args()
        cmake_args += [f"-D{k}={v}" for k, v in cmake_args_dict.items()]

        LLVM_ENABLE_PROJECTS = "llvm;mlir"

        cmake_args += [f"-DLLVM_ENABLE_PROJECTS={LLVM_ENABLE_PROJECTS}"]

        # The ROCm fork compiles MLIR's multithreading out unless
        # MLIR_ENABLE_THREADS is defined, and aiecc runs the per-device pass
        # pipelines on the context's threads.
        threads = "-DMLIR_ENABLE_THREADS=1"
        cxx_flags = [
            i for i, a in enumerate(cmake_args) if a.startswith("-DCMAKE_CXX_FLAGS=")
        ]
        if cxx_flags:
            cmake_args[cxx_flags[-1]] += f" {threads}"
        else:
            cmake_args += [f"-DCMAKE_CXX_FLAGS={threads}"]

        if "CMAKE_ARGS" in os.environ:
            cmake_args += [item for item in os.environ["CMAKE_ARGS"].split(" ") if item]

        build_args = []
        if self.compiler.compiler_type != "msvc":
            if not cmake_generator or cmake_generator == "Ninja":
                try:
                    import ninja

                    ninja_executable_path = Path(ninja.BIN_DIR) / "ninja"
                    cmake_args += [
                        "-GNinja",
                        f"-DCMAKE_MAKE_PROGRAM:FILEPATH={ninja_executable_path}",
                    ]
                except ImportError:
                    pass

        else:
            single_config = any(x in cmake_generator for x in {"NMake", "Ninja"})
            contains_arch = any(x in cmake_generator for x in {"ARM", "Win64"})
            if not single_config and not contains_arch:
                PLAT_TO_CMAKE = {
                    "win32": "Win32",
                    "win-amd64": "x64",
                    "win-arm32": "ARM",
                    "win-arm64": "ARM64",
                }
                cmake_args += ["-A", PLAT_TO_CMAKE[self.plat_name]]
            if not single_config:
                cmake_args += [
                    f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_{cfg.upper()}={extdir}"
                ]
                build_args += ["--config", cfg]

        if sys.platform.startswith("darwin"):
            osx_version = os.getenv("OSX_VERSION", "11.6")
            cmake_args += [f"-DCMAKE_OSX_DEPLOYMENT_TARGET={osx_version}"]
            # Cross-compile support for macOS - respect ARCHFLAGS if set
            archs = re.findall(r"-arch (\S+)", os.environ.get("ARCHFLAGS", ""))
            if archs:
                cmake_args += ["-DCMAKE_OSX_ARCHITECTURES={}".format(";".join(archs))]

        if "PARALLEL_LEVEL" not in os.environ:
            build_args += [f"-j{str(2 * os.cpu_count())}"]
        else:
            build_args += [f"-j{os.environ.get('PARALLEL_LEVEL')}"]

        build_temp = Path(self.build_temp) / ext.name
        if not build_temp.exists():
            build_temp.mkdir(parents=True)

        print("ENV", pprint(os.environ), file=sys.stderr)
        print("cmake", " ".join(cmake_args), file=sys.stderr)

        subprocess.run(
            ["cmake", ext.sourcedir, *cmake_args], cwd=build_temp, check=True
        )
        subprocess.run(
            ["cmake", "--build", ".", "--target", "install", *build_args],
            cwd=build_temp,
            check=True,
        )


cmake_txt = open("llvm-project/cmake/Modules/LLVMVersion.cmake").read()
llvm_version = []
for v in ["LLVM_VERSION_MAJOR", "LLVM_VERSION_MINOR", "LLVM_VERSION_PATCH"]:
    vn = re.findall(rf"set\({v} (\d+)\)", cmake_txt)
    assert vn, f"couldn't find {v} in cmake txt"
    llvm_version.append(vn[0])

commit_hash = os.environ.get("LLVM_PROJECT_COMMIT", "DEADBEEF")

now = datetime.now()
llvm_datetime = os.environ.get(
    "DATETIME", f"{now.year}{now.month:02}{now.day:02}{now.hour:02}"
)

version = f"{llvm_version[0]}.{llvm_version[1]}.{llvm_version[2]}.{llvm_datetime}+"
version += commit_hash

llvm_url = f"https://github.com/llvm/llvm-project/commit/{commit_hash}"

_llvm_license_src = Path("llvm-project") / "LICENSE.TXT"
if _llvm_license_src.exists():
    shutil.copy(_llvm_license_src, Path(__file__).parent / "LICENSE")

setup(
    name="mlir" if check_env("ENABLE_RTTI", 1) else "mlir-no-rtti",
    version=version,
    author="Maksim Levental",
    author_email="maksim.levental@gmail.com",
    maintainer="AMD Inc.",
    description=f"MLIR distribution as wheel. Created at {now} build of {llvm_url}",
    long_description=f"MLIR distribution as wheel. Created at {now} build of [llvm/llvm-project/{commit_hash}]({llvm_url})",
    long_description_content_type="text/markdown",
    url="https://github.com/Xilinx/mlir-aie",
    license="Apache-2.0 WITH LLVM-exception",
    license_files=["LICENSE"],
    project_urls={
        "Source": "https://github.com/Xilinx/mlir-aie",
        "Upstream LLVM": "https://github.com/llvm/llvm-project",
        "Issues": "https://github.com/Xilinx/mlir-aie/issues",
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "License :: OSI Approved :: Apache Software License",
        "Topic :: Software Development :: Compilers",
        "Programming Language :: Python :: 3",
        "Operating System :: POSIX :: Linux",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: MacOS",
    ],
    ext_modules=[CMakeExtension("mlir", sourcedir="llvm-project/llvm")],
    cmdclass={
        "build_ext": CMakeBuild,
        "bdist_wheel": bdist_wheel,
    },
    zip_safe=False,
    download_url=llvm_url,
)
