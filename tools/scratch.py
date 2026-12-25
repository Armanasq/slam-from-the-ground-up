"""Keep the "Write it yourself" sections and their files the same. chapters/NN-slug/scratch.py is the chapter's method written
from nothing: numpy, scipy and cv2 only, never slamfoundry. In index.qmd a line <<name>> becomes that function, class or test,
<<header>> what stands before the first one, <<run>> what stands after the last, and <<output>> what the file prints. Blocks
already on the page are refreshed.
Usage: python tools/scratch.py [NN ...] [--check]. It fails when a piece is on the page twice or not at all, when a line is
wider than the page (76), when another package is imported, or when the file does not run with warnings as errors.
--check changes nothing and fails if the page would change.
A scratch.cu beside it (chapter 37) is CUDA C++ that scratch.py builds; its function f is the piece <<cu_f>>, and what stands
before the first one <<cu_header>>. Without nvcc or a card the file is not run and the printed output stays as it is."""
import argparse
import ast
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import freeze_surface

ROOT = Path(__file__).resolve().parents[1]
FENCE = '```{{.{lang} filename="{name}"}}\n{body}\n```'


def pieces(text):
    lines, out, first, last = text.splitlines(), {}, None, 0
    for n in ast.parse(text).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            a = min([n.lineno] + [d.lineno for d in n.decorator_list]) - 1
            first, last = a if first is None else first, n.end_lineno
            assert n.name not in ("header", "run", "output", *out), f"line {n.lineno}: {n.name} is taken, rename it"
            out[n.name] = "\n".join(lines[a:last])
        elif first is not None and not isinstance(n, ast.If):
            raise SystemExit(f"line {n.lineno}: put constants above the first function, so that <<header>> holds them")
    return {"header": "\n".join(lines[:first]).strip(), **out, "run": "\n".join(lines[last:]).strip()}


CU_NAME = re.compile(r"^(?!using|#|//|template)[^\n(=]*?(\w+)\(", re.M)


def cu_pieces(text):
    """The functions of a CUDA file. One starts after a blank line and ends with a } in the first column."""
    out, head = {}, []
    for part in re.split(r"\n\n(?=\S)", text.strip()):
        name = CU_NAME.search(part) if part.endswith("}") else None
        if name is None:
            assert not out, f"put this above the first function:\n{part}"
            head.append(part)
        else:
            assert f"cu_{name[1]}" not in out, f"{name[1]} is there twice"
            out[f"cu_{name[1]}"] = part
    return {"cu_header": "\n\n".join(head), **out}


@functools.lru_cache(1)
def cuda_works():
    """There is a card, and an nvcc that knows it: a distribution's nvcc is often older than the card."""
    if not (shutil.which("nvcc") and Path("/dev/nvidia0").exists()):
        return False
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "a.cu").write_text("__global__ void f() {}\n")
        return not subprocess.run(["nvcc", "-arch=native", "-c", "a.cu", "-o", "a.o"], cwd=tmp, capture_output=True).returncode


def run(path):
    """What the file prints, alone in an empty folder, started as a reader would start it. None: this machine cannot."""
    cu = path.with_suffix(".cu")
    if cu.exists() and not cuda_works():
        return None
    with tempfile.TemporaryDirectory() as tmp:
        for f in filter(Path.exists, (path, cu)):
            (Path(tmp) / f.name).write_text(f.read_text())
        r = subprocess.run([sys.executable, "-W", "error", "scratch.py"], cwd=tmp, capture_output=True, text=True, timeout=120,
                           env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "OPENBLAS_NUM_THREADS")})
    assert r.returncode == 0, f"{path}:\n{r.stdout[-500:]}{r.stderr[-1500:]}"
    return r.stdout.strip()


NUM = re.compile(r"-?\d+(?:\.(\d+))?(?:e([-+]?\d+))?")


def same_arithmetic():
    """Whether NumPy and SciPy round here as on the machine that printed the pages."""
    return freeze_surface.arithmetic() == json.loads((ROOT / "tests/surface.json").read_text())["arithmetic"]


def same_output(a, b, digits=True):
    """Equal text, and numbers equal up to one unit in the last printed digit: linear algebra libraries and processors round
    differently. One printed as 3e-13 shows the size of a rounding error and may differ by a factor of ten. digits=False compares the
    words only: a file that shows a method failing prints numbers that no two processors agree on."""
    if re.sub(r"\s+", " ", NUM.sub("#", a)) != re.sub(r"\s+", " ", NUM.sub("#", b)):
        return False

    if not digits:
        return True

    def close(x, y):
        p, q = float(x[0]), float(y[0])
        if x[2] and not x[1]:
            return p * q > 0 and max(p / q, q / p) <= 10.001 or p == q
        return abs(p - q) <= 1.001 * 10.0 ** (int(x[2] or 0) - len(x[1] or "")) * ("." in x[0])
    return all(close(x, y) for x, y in zip(NUM.finditer(a), NUM.finditer(b)))


def sync(d, check, digits):
    text, page = (d / "scratch.py").read_text(), (d / "index.qmd").read_text()
    wide = [i for i, l in enumerate(text.splitlines(), 1) if len(l) > 76]
    assert not wide, f"{d.name}: lines wider than the page: {wide}"
    used = {a.name.split(".")[0] for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Import) for a in n.names}
    used |= {n.module.split(".")[0] for n in ast.walk(ast.parse(text)) if isinstance(n, ast.ImportFrom)}
    assert used - set(sys.stdlib_module_names) <= {"numpy", "scipy", "cv2"}, f"{d.name}: imports {used}"
    code, name = pieces(text), f"chapters/{d.name}/scratch.py"
    blocks = {k: FENCE.format(lang="python", name=name, body=v) for k, v in code.items()}
    cu, cu_name = d / "scratch.cu", f"chapters/{d.name}/scratch.cu"
    if cu.exists():
        more = cu_pieces(cu.read_text())
        blocks |= {k: FENCE.format(lang="cpp", name=cu_name, body=v) for k, v in more.items()}
        wide = [i for i, l in enumerate(cu.read_text().splitlines(), 1) if len(l) > 76]
        assert not wide, f"{d.name}: lines of scratch.cu wider than the page: {wide}"
    printed = run(d / "scratch.py")
    blocks["output"] = None if printed is None else FENCE.format(lang="text", name="python scratch.py", body=printed)
    shown = Counter()

    def place(m):
        k = m[1] or ("output" if m[2] == "text" else None)
        if k is None and m[2] == "cpp":
            f = CU_NAME.search(m[3]) if m[3].rstrip().endswith("}") else None
            k = f"cu_{f[1]}" if f else "cu_header"
        if k is None:       # a block already on the page: find its piece by the first name it defines
            f = re.search(r"^(?:def|class) (\w+)", m[3], re.M)
            k = f[1] if f else "run" if m[3].startswith("if ") else "header"
        assert k in blocks, f"{d.name}: the page shows {k}, which is not in scratch.py"
        shown[k] += 1
        if k == "output" and printed is None:
            return m[0]
        if k == "output" and check and m[3] and same_output(m[3].strip(), printed, digits):
            return m[0]
        return blocks[k]

    old = rf'^```\{{\.(python|cpp|text) filename="(?:{re.escape(name)}|{re.escape(cu_name)}|python scratch\.py)"\}}\n(.*?)^```$'
    new = re.sub(rf"^<<(\w+)>>$|{old}", place, page, flags=re.M | re.S)
    assert set(shown) == set(blocks) and max(shown.values()) == 1, \
        f"{d.name}: not shown {sorted(set(blocks) - set(shown))}, shown twice {[k for k, v in shown.items() if v > 1]}"
    if new != page:
        new_lines = [l for l in new.splitlines() if l not in page.splitlines()][:20]
        assert not check, "\n".join([f"{d.name}: the page is out of date, run python tools/scratch.py {d.name[:2]}. New:", *new_lines])
        (d / "index.qmd").write_text(new)
    return f"{d.name}: {len(text.splitlines())} lines, {sum(k.startswith('test_') for k in code)} tests"


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("chapters", nargs="*")
    a.add_argument("--check", action="store_true")
    a = a.parse_args()
    digits = same_arithmetic()
    ds = [p.parent for p in sorted(ROOT.glob("chapters/*/scratch.py")) if not a.chapters or p.parent.name[:2] in a.chapters]
    with ThreadPoolExecutor(4) as ex:
        for line in ex.map(lambda d: sync(d, a.check, digits), ds):
            print(line)
