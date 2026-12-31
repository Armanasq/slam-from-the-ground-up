"""setup.py and MANIFEST.in. The source package is the same with and without nvcc, CUDA is built for the cards that were named, and a
linker that does not take the Rust loop leaves the C++ one. nvcc and rustc are stand-ins here: shell scripts on the PATH."""
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
from pathlib import Path

import pytest

pytest.importorskip("setuptools")
pytest.importorskip("pybind11")
ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "setup.py").exists() or os.name != "posix", reason="needs setup.py of the repository and sh")


def script(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + text)
    path.chmod(0o755)
    return path


def python(at, *args, path, **env):
    return subprocess.run([sys.executable, *args], cwd=at, env={**os.environ, "PATH": str(path), **env}, capture_output=True, text=True)


def test_the_source_package_is_the_same_with_and_without_nvcc(tmp_path):
    src = tmp_path / "src"
    skip = shutil.ignore_patterns("__pycache__", "*.so", "*.pyd", "*.egg-info")
    for name in ("slamfoundry", "tests", "docs", "tools", "examples", "setup.py", "pyproject.toml", "MANIFEST.in", "README.md", "LICENSE", "references.bib"):
        if (ROOT / name).is_dir():
            shutil.copytree(ROOT / name, src / name, ignore=skip)
        elif (ROOT / name).exists():
            shutil.copy(ROOT / name, src / name)
    script(tmp_path / "with" / "nvcc", "")
    (tmp_path / "without").mkdir()
    files = {}
    for machine in ("with", "without"):
        r = python(src, "-c", f"from setuptools import build_meta; build_meta.build_sdist('../dist-{machine}')", path=tmp_path / machine)
        assert r.returncode == 0, r.stderr
        with tarfile.open(next((tmp_path / f"dist-{machine}").glob("*.tar.gz"))) as t:
            files[machine] = {m.name.split("/", 1)[1] for m in t.getmembers() if m.isfile()}
    assert files["with"] == files["without"]
    there = {p.relative_to(src).as_posix() for top in ("slamfoundry", "tests", "examples") for p in (src / top).rglob("*")
             if p.is_file() and "egg-info" not in p.as_posix()}
    there |= {f"docs/{n}.md" for n in ("architecture", "known-issues", "native-kernels", "where-to-look")}       # read by tests
    there |= {"tools/planted_faults.json", "tools/plant_faults.py", "references.bib"}
    assert there <= files["without"], sorted(there - files["without"])
    assert {"slamfoundry/_native/ba_cuda.cu", "slamfoundry/_native/registration.rs", "tests/surface.json"} <= there     # the glob saw them


def project(tmp_path, **sources):
    """setup.py over a _native folder that holds only these files."""
    (tmp_path / "slamfoundry" / "_native").mkdir(parents=True)
    shutil.copy(ROOT / "setup.py", tmp_path)
    for name, text in sources.items():
        (tmp_path / "slamfoundry" / "_native" / name.replace("__", ".")).write_text(text)
    return tmp_path


@pytest.mark.parametrize("named, flags", [
    (None, ["-arch=native"]),
    ("all-major", ["-arch=all-major"]),
    ("sm_75,sm_86", ["-gencode=arch=compute_75,code=sm_75", "-gencode=arch=compute_86,code=sm_86"]),
])
def test_cuda_is_built_for_the_named_cards(tmp_path, named, flags):
    at = project(tmp_path, toy_cuda__cu="")
    script(at / "bin" / "nvcc", f"printf '%s\\n' \"$@\" > {at}/command\nfor a; do last=$a; done\n: > \"$last\"\n")
    env = {} if named is None else {"SLAMFOUNDRY_CUDA_ARCH": named}
    r = python(at, "setup.py", "build_ext", "--inplace", path=at / "bin", **env)
    assert r.returncode == 0, r.stderr
    command = (at / "command").read_text().split("\n")
    assert [a for a in command if a.startswith(("-arch", "-gencode"))] == flags
    assert "-fmad=false" in command and "slamfoundry/_native/toy_cuda.cu" in command


def test_a_wrong_name_of_a_card_stops_the_build(tmp_path):
    at = project(tmp_path, toy_cuda__cu="")
    script(at / "bin" / "nvcc", "exit 1\n")
    r = python(at, "setup.py", "build_ext", "--inplace", path=at / "bin", SLAMFOUNDRY_CUDA_ARCH="sm_86 -shared")
    assert r.returncode != 0 and "SLAMFOUNDRY_CUDA_ARCH" in r.stderr


TOY = """#include <pybind11/pybind11.h>
PYBIND11_MODULE(toy, m) {
#ifdef RUST_LOOP
    m.attr("rust") = true;
#else
    m.attr("rust") = false;
#endif
}
"""


@pytest.mark.skipif(not shutil.which((sysconfig.get_config_var("CXX") or "c++").split()[0]), reason="no C++ compiler")
def test_a_rust_library_that_does_not_link_leaves_the_cpp_loop(tmp_path):
    at = project(tmp_path, toy__cpp=TOY, toy__rs="")
    script(at / "bin" / "rustc", 'for a; do last=$a; done\necho "not a library" > "$last"\n')                     # -o is the last
    r = python(at, "setup.py", "build_ext", "--inplace", path=f"{at / 'bin'}{os.pathsep}{os.environ['PATH']}")
    built = list((at / "slamfoundry" / "_native").glob("toy*.so"))
    assert r.returncode == 0 and built, r.stdout + r.stderr
    load = ("import importlib.util as u; s = u.spec_from_file_location('toy', %r); m = u.module_from_spec(s); s.loader.exec_module(m); "
            "print(m.rust)" % str(built[0]))
    assert subprocess.run([sys.executable, "-c", load], capture_output=True, text=True).stdout.strip() == "False"


@pytest.mark.skipif(not shutil.which((sysconfig.get_config_var("CXX") or "c++").split()[0]), reason="no C++ compiler")
def test_a_changed_header_builds_the_kernel_again(tmp_path):
    at = project(tmp_path, toy__cpp='#include "core/number.h"\n#include <pybind11/pybind11.h>\nPYBIND11_MODULE(toy, m) { m.attr("number") = NUMBER; }\n')
    header = at / "slamfoundry" / "_native" / "core" / "number.h"
    header.parent.mkdir()
    load = "import glob, importlib.util as u; s = u.spec_from_file_location('toy', glob.glob('slamfoundry/_native/toy*.so')[0]); " \
           "m = u.module_from_spec(s); s.loader.exec_module(m); print(m.number)"
    for number in ("1", "2"):
        header.write_text(f"#define NUMBER {number}\n")
        os.utime(header, (os.path.getmtime(header) + int(number),) * 2)          # newer than a module built within this second
        r = python(at, "setup.py", "build_ext", "--inplace", path=os.environ["PATH"])
        assert r.returncode == 0, r.stderr
        assert python(at, "-c", load, path=os.environ["PATH"]).stdout.strip() == number


@pytest.mark.skipif(not shutil.which((sysconfig.get_config_var("CXX") or "c++").split()[0]), reason="no C++ compiler")
def test_the_headers_for_cpp_need_no_python_and_leave_names_free(tmp_path):
    """core/*.h, into two files of one program that uses the plain names itself: nothing of Python is read, no name is taken and
    nothing is defined twice."""
    native = ROOT / "slamfoundry" / "_native"
    names = "Point Near Node View VIEW Best nearest dist2 add_pair unpack registration_sums"
    names += " similarity Bound Search search between between2 between3 M3 Pose3 hat norm times inverse mirror rows reference step"
    names += " N pack walk tangent_planes touched beams surface Mesh Edges Sum Sums Beams OFF Odds Use Tile Box Tiles cast count"
    names += " Grid Plane Normal Voxels voxel_keys keep_first keep_central voxel_means plane_normal later ifloor bits_of BLOCK"
    names += " Camera camera project solve3 gauss_newton rows propagate coef exp_and_jr put vec mat mul mul_apart transpose V3"
    names += " word distances nearest_two"                                                              # features.h
    names += " GRAVITY mul tmul mulv tmulv poly Coef coef norm3 log3 imu_factor BEHIND Window idx XS PS"               # window.h
    names += " Size to_camera chain bal_observation inverse bal_blocks pinhole_observation pinhole_blocks with_camera_size accumulate"      # ba.h
    names += " normal_blocks bal_residual pinhole_residual group observed_normal bal_normal pinhole_normal inverses by_point eliminate schur block_of schur_blocks back_substitute"
    text = "".join(f"namespace {n} {{}}\n" for n in names.split())
    text += "".join(f'#include "core/{p.name}"\n' for p in sorted((native / "core").glob("*.h")))
    (tmp_path / "a.cpp").write_text(text + "int main() {}\n")
    (tmp_path / "b.cpp").write_text(text)
    cxx = [*(sysconfig.get_config_var("CXX") or "c++").split()[:1], "-std=c++17", "-pthread", f"-I{native}"]
    r = subprocess.run([*cxx, "a.cpp", "b.cpp", "-o", "both"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    read = subprocess.run([*cxx, "-M", "a.cpp"], cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    assert "pybind11" not in read and "Python.h" not in read


def test_no_cloned_function_is_static():
    """ld 2.38 with -s (LDFLAGS=-s, or setup.py for a kernel with a Rust loop) leaves the pointer of a static function with
    target_clones unfilled, and the kernel crashes on its first call."""
    clone = r"^(?:\w*CLONES\b|__attribute__\(\(target_clones\(.*)\s*(?:#endif\s+)?static\b"
    sources = [p for p in (ROOT / "slamfoundry" / "_native").rglob("*") if p.suffix in (".cpp", ".h")]
    bad = sorted(p.name for p in sources if re.search(clone, p.read_text(), re.M))
    assert bad == []
