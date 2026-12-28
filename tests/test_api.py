"""tools/make_api.py: the stubs that tell an editor where the flat names are, docs/api.md and the evidence table of docs/maturity.md.

Known answers from outside the generator: what Python itself finds in each module once it is imported, the names the chapters use (tests/surface.json),
and what jedi and mypy, which run no code of slamfoundry, resolve."""
import ast
import importlib
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import slamfoundry

ROOT = Path(slamfoundry.__file__).parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "tools/make_api.py").exists() or not (ROOT / "docs/api.md").exists(), reason="needs the repository")
FLAT = {f.split(".")[1]: home for f, home in slamfoundry._HOME.items() if not f.split(".")[1].startswith("_")}
HOMES = {home: f"slamfoundry.{name}" for name, home in FLAT.items()}
MODULES = [HOMES.get(f"slamfoundry.{layer}.{p.stem}", f"slamfoundry.{layer}.{p.stem}")
           for layer in slamfoundry._LAYERS for p in sorted((ROOT / "slamfoundry" / layer).glob("[!_]*.py"))]


def sections():
    """{module: its part of docs/api.md}."""
    parts = re.split(r"^## `(slamfoundry\.[\w.]+)`$", (ROOT / "docs/api.md").read_text(), flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


def listed(section):
    heads = set(re.findall(r"^### `[\w.]+\.(\w+)`$", section, re.M))
    lines = "\n".join(l for l in section.splitlines() if l.startswith(("Constants: ", "Also here")))
    return heads | set(re.findall(r"`(\w+)(?: = |` \()", lines))


def test_the_written_files_are_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "tools/make_api.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_the_stubs_name_what_the_table_names():
    pkg = ROOT / "slamfoundry"
    assert {p.stem for p in pkg.glob("*.pyi")} == {*FLAT, "__init__"} and (pkg / "py.typed").exists()
    init = {a.asname for n in ast.parse((pkg / "__init__.pyi").read_text()).body if isinstance(n, ast.ImportFrom) for a in n.names}
    assert init == {*FLAT, *slamfoundry._LAYERS}
    for name, home in FLAT.items():
        node, = ast.parse((pkg / f"{name}.pyi").read_text()).body
        assert f"slamfoundry.{node.module}" == home


def test_the_reference_has_every_module():
    assert list(sections()) == MODULES


@pytest.mark.parametrize("name", MODULES)
def test_every_public_name_of_the_imported_module_is_in_the_reference(name):
    module = importlib.import_module(name)
    outside = {a.asname or a.name for n in ast.walk(ast.parse(Path(module.__file__).read_text())) if isinstance(n, ast.ImportFrom)
               and not n.level and not n.module.startswith("slamfoundry") for a in n.names}              # taken from the standard library, SciPy, ...
    public = {k for k, v in vars(module).items() if not k.startswith("_") and not inspect.ismodule(v)}
    assert not public - outside - listed(sections()[name])


def test_every_name_the_chapters_use_is_in_the_reference():
    used, found = json.loads((ROOT / "tests/surface.json").read_text())["names"], sections()
    gone = []
    for full in used:
        module, name = full.split(".")
        if name.startswith("_") or inspect.ismodule(getattr(importlib.import_module(f"slamfoundry.{module}"), name)):
            continue
        if name not in listed(found[f"slamfoundry.{module}"]):
            gone.append(full)
    assert not gone


def test_the_evidence_points_at_something():
    rows = re.findall(r"^\| `(slamfoundry\.[\w.]+)` \|(.*)\|$", (ROOT / "docs/maturity.md").read_text(), re.M)
    assert [n for n, _ in rows] == MODULES
    for name, cells in rows:
        stem = name.rsplit(".", 1)[1]
        independent = cells.split("|")[0]
        assert independent.strip() == "none" or "`tests/" in independent, f"{name}: an independent answer is a test"
        for path in re.findall(r"`([\w.-]+/[\w./-]+)`", cells):
            assert path.startswith("chapters/") or (ROOT / path).exists(), f"{name}: {path}"
        for path in re.findall(r"`(tests/\w+\.py)`", independent):
            assert re.search(rf"\b{stem}\b", (ROOT / path).read_text()), f"{name}: {path} does not name it"
        for number in re.findall(r"chapters? (\d\d)(?: and (\d\d))?", cells):
            for n in filter(None, number):
                if (ROOT / "chapters").is_dir():                       # the course; the library alone has no chapters
                    lab, = (ROOT / "chapters").glob(f"{n}-*/validate.py")
                    assert re.search(rf"\b{stem}\b", lab.read_text()), f"{name}: {lab} does not use it"


PROBE = """import slamfoundry
slamfoundry.vio.StereoInertial
from slamfoundry.vio import State
from slamfoundry.lie import exp_so3
from slamfoundry import lio
lio.Odometry
"""


def test_jedi_finds_the_flat_names():
    jedi = pytest.importorskip("jedi")
    script = jedi.Script(PROBE, project=jedi.Project(ROOT, added_sys_path=[str(ROOT)]))
    for line, text in enumerate(PROBE.splitlines(), 1):
        if line == 1:
            continue
        found = script.goto(line, len(text), follow_imports=True)
        assert [n.name for n in found] == [re.findall(r"\w+", text)[-1]], text
        assert str(found[0].module_path).startswith(str(ROOT / "slamfoundry")), text


def test_mypy_finds_the_flat_names(tmp_path, monkeypatch):
    api = pytest.importorskip("mypy.api")
    (tmp_path / "probe.py").write_text(PROBE + "reveal_type(slamfoundry.vio.State)\nslamfoundry.vio.no_such_name\n")
    monkeypatch.setenv("MYPYPATH", str(ROOT))
    monkeypatch.chdir(tmp_path)
    out = api.run(["--no-incremental", "--follow-imports=silent", "--python-executable", sys.executable, "probe.py"])[0]
    errors = [l for l in out.splitlines() if ": error:" in l]
    assert len(errors) == 1 and "no_such_name" in errors[0], out                 # the planted wrong name is the only error
    assert "estimation._vio_sim.State" in out, out                    # the part that defines it
