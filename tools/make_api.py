"""Writes what a reader and an editor need to know about the public names, without running any of them.

    python tools/make_api.py           writes the files
    python tools/make_api.py --check   exit code 1 if one of them is out of date (tests/test_api.py does this)

slamfoundry/__init__.pyi and one slamfoundry/<name>.pyi per flat name: an editor or a type checker does not run the finder in
slamfoundry/__init__.py, so these tell it where slamfoundry.vio is. They are made from the same table, _LAYERS, as the finder.
docs/api.md: every public name of every module, with its signature and docstring, read from the source with ast. Beside each
module stands its evidence, copied from the table of docs/maturity.md."""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "slamfoundry"
sys.path.insert(0, str(ROOT))
import slamfoundry                                                    # noqa: E402  loads no module

HEAD = "# Written by tools/make_api.py from _LAYERS in __init__.py. Do not edit.\n"
COLUMNS = "Independent answer", "Real data", "Held back"


# ---------------------------------------------------------------- stubs

def stubs():
    """{path: text} of the stubs."""
    flat = {f.split(".")[1]: home for f, home in slamfoundry._HOME.items() if not f.split(".")[1].startswith("_")}
    out = {PKG / f"{name}.pyi": HEAD + f"from .{home.removeprefix('slamfoundry.')} import *\n" for name, home in flat.items()}
    init = [f"from . import {name} as {name}" for name in (*slamfoundry._LAYERS, *(n for n in flat if n not in slamfoundry._LAYERS))]
    for node in ast.parse((PKG / "__init__.py").read_text()).body:          # functions of the package itself
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            init.append(f"def {node.name}({ast.unparse(node.args)}){returns}: ...")
    out[PKG / "__init__.pyi"] = HEAD + "\n".join(init) + "\n"
    return out


# ---------------------------------------------------------------- reference

def modules():
    """[(public name, path)], layer by layer. A module with a flat name is listed under it."""
    flat = {home: name for name, home in slamfoundry._HOME.items()}
    out = []
    for layer in slamfoundry._LAYERS:
        for path in sorted((PKG / layer).glob("[!_]*.py")):
            home = f"slamfoundry.{layer}.{path.stem}"
            out.append((flat.get(home, home), path))
    return out


def body(tree):
    """The statements at the top level of a module or class, those under if, try and with too."""
    for node in tree.body if hasattr(tree, "body") else tree:
        if isinstance(node, (ast.If, ast.Try, ast.With)):
            for part in ("body", "orelse", "finalbody"):
                yield from body(getattr(node, part, []))
            for handler in getattr(node, "handlers", []):
                yield from body(handler.body)
        else:
            yield node


def doc(node, indent=""):
    text = ast.get_docstring(node)
    return "" if not text else "\n" + "\n".join(f"{indent}{line}".rstrip() for line in text.splitlines())


def signature(node, name, drop_self=False):
    args = ast.unparse(node.args)
    if drop_self:
        args = re.sub(r"^\w+(, |$)", "", args)
    return f"{name}({args})"


def methods(cls, classes):
    """{name: (node, class that has it)} of the public methods, those of private base classes of the same module too."""
    out = {}
    for base in cls.bases:
        if isinstance(base, ast.Name) and base.id.startswith("_") and base.id in classes:
            out |= methods(classes[base.id], classes)
    for node in body(cls):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            out[node.name] = node, cls.name
    return out


def describe_class(node, classes):
    fields = [ast.unparse(a) for a in body(node) if isinstance(a, ast.AnnAssign) and not ast.unparse(a.target).startswith("_")]
    init = next((f for f in body(node) if isinstance(f, ast.FunctionDef) and f.name == "__init__"), None)
    for base in node.bases:                                                     # a constructor inherited from a private base
        if init is None and isinstance(base, ast.Name) and base.id in classes:
            init = next((f for f in body(classes[base.id]) if isinstance(f, ast.FunctionDef) and f.name == "__init__"), None)
    text = signature(init, node.name, drop_self=True) if init else node.name
    bases = [ast.unparse(b) for b in node.bases if not ast.unparse(b).startswith("_")]
    if bases:
        text += f"\n    is a {', '.join(bases)}"
    if fields:
        text += "\n    fields: " + "; ".join(fields)
    text += doc(node, "    ")
    for name, (f, _) in methods(node, classes).items():
        is_property = any(ast.unparse(d) in ("property", "cached_property") for d in f.decorator_list)
        static = any(ast.unparse(d) == "staticmethod" for d in f.decorator_list)
        text += f"\n\n  .{name}" if is_property else "\n\n  ." + signature(f, name, drop_self=not static)
        text += doc(f, "      ")
    return text


def names(path):
    """What one module offers: functions and classes as blocks of text, constants, and names taken from elsewhere in slamfoundry."""
    tree = ast.parse(path.read_text())
    classes = {n.name: n for n in body(tree) if isinstance(n, ast.ClassDef)}
    blocks, constants, elsewhere = {}, {}, {}
    for node in body(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            blocks[node.name] = signature(node, node.name) + doc(node, "    ")
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            blocks[node.name] = describe_class(node, classes)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                parts = target.elts if isinstance(target, ast.Tuple) else [target]
                values = node.value.elts if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple) else [node.value] * len(parts)
                for t, v in zip(parts, values):
                    if isinstance(t, ast.Name) and not t.id.startswith("_"):
                        value = " ".join(ast.unparse(v).split())
                        constants[t.id] = value if len(value) <= 60 else value[:57] + "..."
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and (node.module or "").startswith("_vio_"):     # written in a part
            for found, of_part in zip((blocks, constants, elsewhere), names(path.parent / f"{node.module}.py")):
                found.update({a.name: of_part[a.name] for a in node.names if a.name in of_part})
        elif isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").startswith("slamfoundry")):
            base = path.parents[node.level - 1] if node.level else ROOT
            source = base.joinpath(*(node.module or "").split("."))
            for a in node.names:
                name = a.asname or a.name
                if not name.startswith("_") and not (source / f"{a.name}.py").exists() and not (source / a.name).is_dir():
                    elsewhere[name] = ".".join(source.relative_to(PKG).parts)
    return blocks, constants, elsewhere


def evidence():
    """{module: its three cells} from the table of docs/maturity.md."""
    rows = re.findall(r"^\| `(slamfoundry\.[\w.]+)` \|(.*)\|$", (ROOT / "docs/maturity.md").read_text(), re.M)
    out = {name: [c.strip() for c in cells.split("|")] for name, cells in rows}
    assert len(out) == len(rows) and all(len(c) == len(COLUMNS) and all(c) for c in out.values()), "docs/maturity.md: one row per module, three cells"
    return out


def reference():
    found, rows = modules(), evidence()
    wrong = sorted({n for n, _ in found} ^ set(rows))
    assert not wrong, f"docs/maturity.md and the modules differ: {wrong}"
    have = [sum(not cells[k].startswith("none") for cells in rows.values()) for k in range(len(COLUMNS))]
    out = ["# API reference", "",
           "Written by `python tools/make_api.py` from the docstrings and from [the evidence table](maturity.md). Do not edit it.",
           "A name is public if it does not start with `_`. Modules stand in the order of the [layers](architecture.md).", "",
           f"Of {len(found)} modules, {have[0]} have a test against an answer from outside slamfoundry, {have[1]} a recorded run on real data "
           f"and {have[2]} a check on data held back.", ""]
    out += [f"- [`{name}`](#{name.replace('.', '')})" for name, _ in found]
    for name, path in found:
        blocks, constants, elsewhere = names(path)
        out += ["", f"## `{name}`", "", f"`{path.relative_to(ROOT).as_posix()}`", ""]
        out += [f"- {column}: {cell}" for column, cell in zip(COLUMNS, rows[name])]
        module_doc = doc(ast.parse(path.read_text()))
        if module_doc:
            out += ["", "~~~~text", module_doc.lstrip("\n"), "~~~~"]
        if constants:
            out += ["", "Constants: " + ", ".join(f"`{k} = {v}`" for k, v in constants.items())]
        if elsewhere:
            out += ["", "Also here, from elsewhere in slamfoundry: " + ", ".join(f"`{k}` ({v})" for k, v in sorted(elsewhere.items()))]
        for key, block in blocks.items():
            out += ["", f"### `{name.removeprefix('slamfoundry.')}.{key}`", "", "~~~~text", block, "~~~~"]
    return {ROOT / "docs/api.md": "\n".join(out) + "\n"}


def main(argv):
    files = stubs() | reference()
    extra = set(PKG.glob("*.pyi")) - set(files)                              # a flat name that is gone
    stale = sorted(p for p, text in files.items() if not p.exists() or p.read_text() != text)
    if "--check" in argv:
        for p in (*stale, *extra):
            print(f"out of date: {p.relative_to(ROOT)}; run python tools/make_api.py")
        return 1 if stale or extra else 0
    for p in stale:
        p.write_text(files[p])
    for p in extra:
        p.unlink()
    (PKG / "py.typed").touch()
    print(f"{len(stale)} of {len(files)} files written, {len(extra)} removed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
