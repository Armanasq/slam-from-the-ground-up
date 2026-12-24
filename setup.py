"""The compiled kernels. Everything else about the package is in pyproject.toml.

Each slamkit/_native/<name>.cpp becomes the module slamkit._native.<name>, and each <name>_cuda.cu the module
slamkit._native.<name>_cuda when nvcc is on the PATH. They are optional: without a compiler the install goes on and slamkit
runs on its NumPy code. Build them in a checkout with `python setup.py build_ext --inplace`.
-ffp-contract=off and -fmad=false keep the compilers from fusing a*b+c, so that a result does not depend on the machine."""
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pybind11
from pybind11.setup_helpers import Pybind11Extension
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import CompileError

HERE = Path("slamkit/_native")


class Build(build_ext):
    def build_extension(self, ext):
        if not ext.sources[0].endswith(".cu"):
            return super().build_extension(ext)
        out = Path(self.get_ext_fullpath(ext.name))
        out.parent.mkdir(parents=True, exist_ok=True)
        # native: for the cards in this machine. An older driver of the same major version needs exact cards, not PTX.
        cmd = ["nvcc", "-shared", "-std=c++17", "-O3", "-fmad=false", "-arch=native", "-Xcompiler=-fPIC,-O3,-ffp-contract=off",
               f"-I{pybind11.get_include()}", f"-I{sysconfig.get_path('include')}", *ext.sources, "-o", str(out)]
        print(" ".join(cmd))
        if subprocess.run(cmd).returncode:
            raise CompileError(f"nvcc could not build {ext.name}")


ext = [Pybind11Extension(f"slamkit._native.{p.stem}", [str(p)], cxx_std=17, optional=True,
                         extra_compile_args=["-O3", "-ffp-contract=off"], depends=[str(HERE / "tiles.h")])
       for p in sorted(HERE.glob("*.cpp"))]
if shutil.which("nvcc"):
    ext += [Extension(f"slamkit._native.{p.stem}", [str(p)], optional=True,
                      depends=[str(HERE / "cuda.h"), str(HERE / "tiles.h")])
            for p in sorted(HERE.glob("*_cuda.cu"))]
setup(ext_modules=ext, cmdclass={"build_ext": Build})
