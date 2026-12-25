"""Every code block shown with a filename (```{.python filename="slamfoundry/core/lie_single.py"}, or .cpp) must appear verbatim in that file,
so the book cannot show code the library does not run. Usage: python tools/check_snippets.py [qmd files]. Exit 1 on drift."""
import re, sys, textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCK = re.compile(r'^```+\{\.?(?:python|cpp)[^}]*filename="([^"]+)"[^}]*\}\n(.*?)^```+\s*$', re.M | re.S)


def norm(s):
    return "\n".join(l.rstrip() for l in textwrap.dedent(s).strip().splitlines())


def main(files):
    bad = n = 0
    for f in files:
        for name, code in BLOCK.findall(Path(f).read_text()):
            n += 1
            src = ROOT / name
            body = norm(code)
            text = "\n".join(l.rstrip() for l in src.read_text().splitlines()) if src.exists() else ""
            if body not in text and body not in norm(text):
                # allow the block to be indented differently from the file (a method shown on its own)
                if not any(body == norm("\n".join(text.splitlines()[i:i + len(body.splitlines())]))
                           for i in range(len(text.splitlines()))):
                    print(f"{f}: block for {name} is not in the file:\n{body[:300]}\n"); bad += 1
    print(f"{n} shown block(s), {bad} not found in their files")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or sorted(str(p) for p in [*ROOT.glob("chapters/*/*.qmd"), *ROOT.glob("workshop/*.qmd")])))
