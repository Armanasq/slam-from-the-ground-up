"""Fill the pages from the tested files. Usage: python workshop/expand.py (src/*.qmd -> *.qmd). A line <<file.py:name>> becomes
that function or class, <<file.py:header>> everything before the first one, and <<test:name>> comes from tests/test_myslam.py.
It fails when a function of myslam is shown on no page or on two, so the pages always contain the whole system."""
import ast
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
shown = Counter()


def pieces(path):
    lines = path.read_text().splitlines()
    out, first = {}, None
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            a = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            first = a if first is None else first
            out[node.name] = "\n".join(lines[a:node.end_lineno])
    out["header"] = "\n".join(lines[:first]).strip()
    return out


def block(m):
    name, part = m[1], m[2]
    path = HERE / ("tests/test_myslam.py" if name == "test" else f"myslam/{name}")
    shown[path.name, part] += 1
    code = pieces(path)[part]
    if part == "header" and path.name == "slam.py":
        code = code.strip()
    return f'```{{.python filename="{path.relative_to(HERE.parent)}"}}\n{code}\n```'


if __name__ == "__main__":
    for f in sorted((HERE / "src").glob("*.qmd")):
        text = re.sub(r"^<<([\w.]+):(\w+)>>$", block, f.read_text(), flags=re.M)
        assert "<<" not in text, f
        (HERE / f.name).write_text(text)
    every = {(p.name, part) for p in [*HERE.glob("myslam/[a-z]*.py"), HERE / "tests/test_myslam.py"] for part in pieces(p)}
    assert set(shown) == every, f"not shown: {sorted(every - set(shown))}"
    assert max(shown.values()) == 1, f"shown twice: {[k for k, v in shown.items() if v > 1]}"
    print(f"{len(every)} pieces of code on {len(list((HERE / 'src').glob('*.qmd')))} pages")
