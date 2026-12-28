"""The layers of slamfoundry (docs/architecture.md): a module imports from its own layer or a lower one, no two modules import each other,
and a flat name such as slamfoundry.vio is the module itself, not a copy. The imports are read from the source, so one inside a
function counts too. There are no exceptions; one that has to be made is written here with its reason."""
import ast
import graphlib
import importlib
import pickle
import re
import subprocess
import sys
from pathlib import Path

import pytest

import slamfoundry

ROOT = Path(slamfoundry.__file__).parent
SOURCES = {"slamfoundry." + ".".join(p.relative_to(ROOT).with_suffix("").parts): p.read_text() for p in sorted(ROOT.rglob("*.py"))}
RANK = {layer: i for i, layer in enumerate(slamfoundry._LAYERS)}


def allowed():
    """Layer -> the layers it may use, from the table in docs/architecture.md: a list of names, or "up to" one."""
    table = (ROOT.parent / "docs/architecture.md").read_text().split("## The layers")[1].split("\n\n`_native`")[0]
    order, out = list(RANK), {}
    for row in re.findall(r"^\| `(\w+)` \|.*\| ([^|]+) \|$", table, re.M):
        names = re.findall(r"`(\w+)`", row[1])
        out[row[0]] = {row[0], *(order[:RANK[names[0]] + 1] if row[1].startswith("up to") else names)}
    return out


def imports(name, source, modules):
    """The slamfoundry modules that the source of module `name` imports, with the line. `slamfoundry` alone stands for an import of the package
    or of something it does not have."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = ".".join(name.split(".")[:-node.level] + ([base] if base else []))
            found = [f"{base}.{a.name}" for a in node.names]
        else:
            continue
        for full in found:
            if full.split(".")[0] != "slamfoundry":
                continue
            full = slamfoundry._HOME.get(full, slamfoundry._HOME.get(full.rpartition(".")[0], full))       # a flat name counts as its home
            while full not in modules and f"{full}.__init__" not in modules:                       # a name inside a module
                full = full.rpartition(".")[0]
            yield full, node.lineno


def problems(sources):
    out, graph, may = [], {}, allowed()
    for name, source in sources.items():
        layer = name.split(".")[1]
        for target, line in imports(name, source, sources):
            graph.setdefault(name, set()).add(target)
            to = target.split(".")[1] if "." in target else None
            if to == "_native":                                             # the compiled kernels serve every layer
                continue
            if to is None:
                out.append(f"{name}:{line} imports slamfoundry itself, which hides the module it needs")
            elif layer == "_native" or layer in RANK and RANK[to] > RANK[layer]:
                out.append(f"{name}:{line} imports {target}, from a higher layer")
            elif layer in may and to not in may[layer]:
                out.append(f"{name}:{line} imports {target}, which docs/architecture.md does not allow {layer}")
    try:
        graphlib.TopologicalSorter(graph).prepare()
    except graphlib.CycleError as e:
        out.append("cycle: " + " -> ".join(e.args[1]))
    return out


def test_every_module_is_in_a_layer():
    assert {n.split(".")[1] for n in SOURCES} == {*RANK, "_native", "__init__", "__main__"}


def test_the_table_names_every_layer_and_module():
    text = (ROOT.parent / "docs/architecture.md").read_text()
    assert list(allowed()) == list(RANK)
    for layer in RANK:
        row = next(line for line in text.splitlines() if line.startswith(f"| `{layer}` |")).split("|")[2]
        assert set(re.findall(r"`(\w+)`", row)) == {n.split(".")[2] for n in SOURCES if n.startswith(f"slamfoundry.{layer}.")} - {"__init__", "_lazy"}


def test_imports_go_down():
    assert not problems(SOURCES)


@pytest.mark.parametrize("where, planted, message", [
    ("optim.robust", "from ..frontend import vo", "slamfoundry.optim.robust:1 imports slamfoundry.frontend.vo, from a higher layer"),
    ("optim.robust", "def f():\n    from ..frontend.vo import track", "slamfoundry.optim.robust:2 imports slamfoundry.frontend.vo, from a higher layer"),
    ("optim.robust", "def f():\n    import slamfoundry.vo as v", "slamfoundry.optim.robust:2 imports slamfoundry.frontend.vo, from a higher layer"),
    ("optim.robust", "from slamfoundry.vo import track", "slamfoundry.optim.robust:1 imports slamfoundry.frontend.vo, from a higher layer"),
    ("optim.robust", "import slamfoundry", "slamfoundry.optim.robust:1 imports slamfoundry itself"),
    ("_native.__init__", "from ..core import pose", "slamfoundry._native.__init__:1 imports slamfoundry.core.pose, from a higher layer"),
    ("evaluation.eval", "from ..pipeline import system", "slamfoundry.evaluation.eval:1 imports slamfoundry.pipeline.system, which docs"),
    ("sensors.imu", "def f():\n    from . import preint", "cycle: "),
])
def test_a_planted_import_is_found(where, planted, message):
    found = problems(SOURCES | {f"slamfoundry.{where}": planted + "\n" + SOURCES[f"slamfoundry.{where}"]})
    assert len(found) == 1 and found[0].startswith(message), found


def same(flat, home):
    a, b = importlib.import_module(flat), importlib.import_module(home)
    return a is b and getattr(slamfoundry, flat.split(".")[1]) is b


@pytest.mark.parametrize("flat", slamfoundry._HOME)
def test_a_flat_name_is_the_module_itself(flat):
    assert same(flat, slamfoundry._HOME[flat])


def test_threads_that_import_a_flat_name_at_once_all_get_it():
    """Until this test, three of four threads failed: they had taken an empty module from sys.modules."""
    code = "from concurrent.futures import ThreadPoolExecutor as P\n" \
           "def f(_):\n    from slamfoundry.vio import State\n    return State.__module__\n" \
           "with P(8) as p: print(*set(p.map(f, range(8))))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "slamfoundry.estimation._vio_sim", out.stderr[-500:]             # the part that defines State


def test_the_module_keeps_its_own_spec():
    from slamfoundry import vio
    assert vio.__spec__.name == vio.__name__ == "slamfoundry.estimation.vio"


def test_dir_and_help_show_the_flat_names():
    assert {"vio", "vo", "opt", "lie"} <= set(dir(slamfoundry)) and "_HOME" not in dir(slamfoundry)
    assert "vio" in slamfoundry.__doc__


def test_a_copy_under_a_flat_name_is_found(monkeypatch):
    copy = type(sys)("slamfoundry.vio")
    monkeypatch.setitem(sys.modules, "slamfoundry.vio", copy)
    assert not same("slamfoundry.vio", "slamfoundry.estimation.vio")


def test_a_pickle_that_names_the_flat_module_loads():
    from slamfoundry.estimation import vio
    assert pickle.loads(b"cslamfoundry.vio\nState\n.") is vio.State


def test_importing_the_package_loads_nothing_else():
    code = "import sys, slamfoundry; print(*{m.split('.')[0] for m in sys.modules} & {'scipy', 'cv2', 'torch', 'gtsam', 'numba'}, " \
           "*(m for m in sys.modules if m.startswith('slamfoundry.')))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == ""
