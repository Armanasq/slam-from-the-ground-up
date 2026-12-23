"""Build the book. Quarto passes every value of _variables.yml through every page it renders, about 6 ms per value and page, which for
5000 values made most of the build. This script copies the project to a temporary folder, writes the values into the pages there,
empties the copy's _variables.yml, renders, and brings the result back. The pages in the repository keep {{< var ... >}}, and plain
`quarto render` on them gives the same book, only slowly.
Usage: python tools/build.py html | pdf [--only chapters/NN-slug/index.qmd] [--out DIR]. html goes to _book, pdf to _pdf.
Needs nothing but Python and Quarto. A name without a value stops it."""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAR = re.compile(r"\{\{<\s*var\s+(\S+)\s*>\}\}")


def read_values(path):
    values, group = {}, None
    for line in path.read_text().splitlines():
        if m := re.fullmatch(r"(\w+):", line):
            group = m[1]
        elif m := re.fullmatch(r'  ([^:]+): (".*")', line):
            values[f"{group}.{m[1]}"] = json.loads(m[2])
        else:
            assert not line or line.startswith("#"), f"_variables.yml: {line!r}"
    return values


def main():
    a = argparse.ArgumentParser()
    a.add_argument("format", choices=["html", "pdf"])
    a.add_argument("--only")
    a.add_argument("--out", type=Path)
    a = a.parse_args()
    out = a.out or ROOT / {"html": "_book", "pdf": "_pdf"}[a.format]
    names = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp) / ROOT.name
        for n in filter(None, names.split("\0")):
            if (ROOT / n).is_file():
                (tmp / n).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / n, tmp / n)
        values = read_values(tmp / "_variables.yml")
        count = 0
        for p in tmp.rglob("*.qmd"):
            text, n = VAR.subn(lambda m: values[m[1]], p.read_text())
            count += n
            if n:
                p.write_text(text)
        (tmp / "_variables.yml").write_text("# written into the pages by tools/build.py\n")
        print(f"{count} values written into the pages", flush=True)
        cmd = ["quarto", "render", *([a.only] if a.only else []), "--to", {"html": "coursebook-html", "pdf": "pdf"}[a.format], "--output-dir", "_out"]
        code = subprocess.run(cmd, cwd=tmp).returncode
        if code == 0:
            shutil.rmtree(out, ignore_errors=True)
            shutil.copytree(tmp / "_out", out)
    sys.exit(code)


if __name__ == "__main__":
    main()
