"""The compiled kernels. Everything else about the package is in pyproject.toml.

Each slamfoundry/_native/<name>.cpp becomes the module slamfoundry._native.<name>, and each <name>_cuda.cu the module
slamfoundry._native.<name>_cuda when nvcc is on the PATH. They are optional: without a compiler the install goes on and slamfoundry
runs on its NumPy code. An inner loop <name>.rs is compiled by rustc, if it is there, and linked in place of the C++ one. Build them in a checkout with `python setup.py build_ext --inplace`.
-ffp-contract=off and -fmad=false keep the compilers from fusing a*b+c, so that a result does not depend on the machine.

SLAMFOUNDRY_CUDA_ARCH names the cards the CUDA kernels are built for: native (the default) is the cards of this machine, all and all-major
are nvcc's words, and a list such as sm_75,sm_86 names them one by one."""
import os
import re
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pybind11
from pybind11.setup_helpers import Pybind11Extension
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import CompileError

HERE = Path("slamfoundry/_native")


def cuda_arch(value):
    """nvcc's flags for SLAMFOUNDRY_CUDA_ARCH. A wrong name stops the build here: inside an optional extension it would only leave the kernel out."""
    if value in ("native", "all", "all-major"):
        return [f"-arch={value}"]
    names = value.split(",")
    if not all(re.fullmatch(r"sm_\d+[a-z]?", n) for n in names):
        raise SystemExit(f"SLAMFOUNDRY_CUDA_ARCH={value!r}: use native, all, all-major or a list such as sm_75,sm_86")
    return [f"-gencode=arch=compute_{n[3:]},code={n}" for n in names]


ARCH = cuda_arch(os.environ.get("SLAMFOUNDRY_CUDA_ARCH", "native"))


class Build(build_ext):
    def rust(self, ext):
        """Compile the inner loop <name>.rs, if there is one, and link it in place of the C++ one. Without rustc C++ stays."""
        source, out = Path(ext.sources[0]).with_suffix(".rs"), Path(self.build_temp) / f"{ext.name}.a"
        if not source.exists() or not shutil.which("rustc"):
            return False
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["rustc", "--edition=2021", "--crate-type=staticlib", "-Copt-level=3", "-Cpanic=abort", "-Crelocation-model=pic", str(source), "-o", str(out)]
        print(" ".join(cmd))
        if subprocess.run(cmd).returncode == 0:
            ext.define_macros.append(("RUST_LOOP", None))
            ext.extra_objects.append(str(out))
            ext.libraries += ["pthread", "dl"]
            ext.extra_link_args.append("-s")                    # without the symbols of the Rust library: 5 MB
            return True
        return False

    def build_extension(self, ext):
        if not ext.sources[0].endswith(".cu"):
            plain = {k: list(getattr(ext, k)) for k in ("define_macros", "extra_objects", "libraries", "extra_link_args")}
            if not self.rust(ext):
                return super().build_extension(ext)
            try:
                return super().build_extension(ext)
            except Exception as e:                                  # a linker that does not take these libraries or flags
                print(f"{ext.name}: the Rust loop does not link here ({e}), building with the C++ one")
                vars(ext).update(plain)
                force, self.force = self.force, True
                try:
                    return super().build_extension(ext)
                finally:
                    self.force = force
        out = Path(self.get_ext_fullpath(ext.name))
        out.parent.mkdir(parents=True, exist_ok=True)
        # native by default: an older driver of the same major version needs exact cards, not PTX.
        cmd = ["nvcc", "-shared", "-std=c++17", "-O3", "-fmad=false", *ARCH, "-Xcompiler=-fPIC,-O3,-ffp-contract=off",
               f"-I{pybind11.get_include()}", f"-I{sysconfig.get_path('include')}", *ext.sources, "-o", str(out)]
        print(" ".join(cmd))
        if subprocess.run(cmd).returncode:
            raise CompileError(f"nvcc could not build {ext.name}")


headers = [str(p) for p in (*HERE.rglob("*.h"), *HERE.glob("*.rs"))]   # a changed header builds its kernels again
ext = [Pybind11Extension(f"slamfoundry._native.{p.stem}", [str(p)], cxx_std=17, optional=True, depends=headers,
                         extra_compile_args=["-O3", "-ffp-contract=off"]) for p in sorted(HERE.glob("*.cpp"))]
if shutil.which("nvcc"):
    ext += [Extension(f"slamfoundry._native.{p.stem}", [str(p)], optional=True, depends=headers)
            for p in sorted(HERE.glob("*_cuda.cu"))]
setup(ext_modules=ext, cmdclass={"build_ext": Build})
