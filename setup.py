"""The compiled kernels. Everything else about the package is in pyproject.toml.

Each slamkit/_native/<name>.cpp becomes the module slamkit._native.<name>. They are optional: without a C++ compiler the
install goes on and slamkit runs on its NumPy code. Build them in a checkout with `python setup.py build_ext --inplace`.
-ffp-contract=off keeps the compiler from fusing a*b+c, so that a result does not depend on the machine it was built on."""
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(ext_modules=[Pybind11Extension(f"slamkit._native.{p.stem}", [str(p)], cxx_std=17, optional=True,
                                     extra_compile_args=["-O3", "-ffp-contract=off"])
                   for p in sorted(Path("slamkit/_native").glob("*.cpp"))])
