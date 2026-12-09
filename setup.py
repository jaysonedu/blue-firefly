from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _find_cmake() -> str:
    found = shutil.which("cmake")
    if found:
        return found
    vs_cmake = Path(
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    )
    if vs_cmake.exists():
        return str(vs_cmake)
    raise RuntimeError("cmake executable not found on PATH or in Visual Studio 2022")


class CMakeExtension(Extension):
    def __init__(self, name: str, sourcedir: str = "") -> None:
        super().__init__(name, sources=[])
        self.sourcedir = str(Path(sourcedir).resolve())


class CMakeBuild(build_ext):
    def build_extension(self, ext: CMakeExtension) -> None:
        cmake = _find_cmake()
        extdir = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        extdir.mkdir(parents=True, exist_ok=True)

        cfg = "Debug" if self.debug else "Release"
        build_temp = Path(self.build_temp) / ext.name
        build_temp.mkdir(parents=True, exist_ok=True)

        cmake_args = [
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DCMAKE_BUILD_TYPE={cfg}",
            f"-DFIREFLY_ENABLE_CUDA={os.environ.get('FIREFLY_ENABLE_CUDA', 'OFF')}",
            "-DFIREFLY_BUILD_TESTS=OFF",
        ]

        subprocess.run([cmake, ext.sourcedir, *cmake_args], cwd=build_temp, check=True)
        subprocess.run(
            [cmake, "--build", ".", "--config", cfg, "--target", "_firefly_core", "--parallel"],
            cwd=build_temp,
            check=True,
        )

        # Copy built extension into setuptools' target extdir as well as editable python/firefly.
        pkg_dir = Path(ext.sourcedir) / "python" / "firefly"
        for artifact in pkg_dir.glob("_firefly_core*"):
            if artifact.suffix in {".pyd", ".so"} and artifact.parent != extdir:
                shutil.copy2(artifact, extdir / artifact.name)


setup(
    ext_modules=[CMakeExtension("firefly._firefly_core")],
    cmdclass={"build_ext": CMakeBuild},
)
