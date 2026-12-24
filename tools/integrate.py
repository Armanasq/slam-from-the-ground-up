"""Join finished chapters to the book. Usage: python tools/integrate.py chapters/NN-slug [...]
- adds the named chapters to those already in _quarto.yml and rewrites the list, grouped in the course's parts
  (chapters still being written are never picked up by accident)
- moves entries from chapters/*/refs.bib into references.bib (a key already there is kept and the duplicate dropped)
  and removes the per-chapter `bibliography:` line used for single-file renders
- rewrites the list of chapter ledgers in LEDGER.md
Run it, then tools/check_all.sh. It changes only those three kinds of file."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = [("Foundations", 0, 6), ("Visual front end", 7, 11), ("Back end and full SLAM", 12, 17),
         ("Inertial and proprioceptive sensors", 18, 23), ("Range sensors", 24, 27),
         ("Maps and the world in them", 28, 31), ("Trust and independence", 32, 36),
         ("Speed", 37, 37)]

import sys
q0 = (ROOT / "_quarto.yml").read_text()
listed = {ROOT / m for m in re.findall(r"- (chapters/[^/\s]+)/index\.qmd", q0)}
if len(sys.argv) < 2:
    sys.exit("usage: python tools/integrate.py chapters/NN-slug [...]   (name the chapters to add; nothing is done without them)")
new = {(ROOT / a.rstrip("/")).resolve() for a in sys.argv[1:]}
for d in new:
    assert (d / "index.qmd").exists() and (d / "results.json").exists(), f"{d} is not finished"
ready = sorted(listed | new)

# 1. chapter list
lines = ["  chapters:", "    - index.qmd", "    - roadmap.qmd"]
for name, a, b in PARTS:
    chs = [d for d in ready if a <= int(d.name[:2]) <= b]
    if chs:
        lines += [f'    - part: "{name}"', "      chapters:"] + [
            f"        - chapters/{d.name}/{f}" for d in chs for f in ("index.qmd", "examiner.qmd") if (d / f).exists()]
lines += ['    - part: "Workshop"', "      chapters:"] + [f"        - workshop/{f}.qmd" for f in
          ["index"] + sorted(p.stem for p in (ROOT / "workshop").glob("[0-9]-*.qmd"))]
lines.append("    - references.qmd")
q = (ROOT / "_quarto.yml").read_text()
q = re.sub(r"  chapters:\n(?:    .*\n|      .*\n|        .*\n)+", "\n".join(lines) + "\n", q, count=1)
(ROOT / "_quarto.yml").write_text(q)

# 2. bibliography
bib = ROOT / "references.bib"
main = bib.read_text()
keys = set(re.findall(r"@\w+\{([^,]+),", main))
for rb in sorted(d / "refs.bib" for d in new if (d / "refs.bib").exists()):
    for entry in re.split(r"\n(?=@)", rb.read_text().strip()):
        m = re.match(r"@\w+\{([^,]+),", entry.strip())
        if m and m.group(1) not in keys:
            main = main.rstrip() + "\n\n" + entry.strip() + "\n"; keys.add(m.group(1))
    rb.unlink()
bib.write_text(main)
for d in (new or ready):
    f = d / "index.qmd"; t = f.read_text()
    t2 = re.sub(r"^bibliography:.*\n", "", t, flags=re.M)
    t2 = re.sub(r"\A---\n---\n", "", t2)            # front matter left empty
    # LaTeX (unicode-math) needs braces round a command used as a sub- or superscript: _\mathcal{X} -> _{\mathcal{X}}.
    # MathJax accepts both, so the HTML never shows the problem; the PDF build fails on it.
    t2 = re.sub(r"([_^])(\\(?:mathcal|mathbf|mathrm|boldsymbol|operatorname|text|bar|hat|tilde)\{[^{}]*\})", r"\1{\2}", t2)
    if t2 != t:
        f.write_text(t2)

# 3. ledger
led = ROOT / "LEDGER.md"
start, end = "<!-- chapters: written by tools/integrate.py -->\n", "<!-- end of chapters -->\n"
head, rest = led.read_text().split(start)
rows = [f"- [Chapter {d.name[:2]}: {re.search(r'^# (.+?)(?: [{].*)?$', (d / 'index.qmd').read_text(), re.M).group(1)}](chapters/{d.name}/ledger.md)\n"
        for d in ready if (d / "ledger.md").exists()]
led.write_text(head + start + "".join(rows) + end + rest.split(end)[1])
print(f"{len(ready)} chapters in the book; {len(keys)} bibliography keys; {len(rows)} chapter ledgers")

# 4. cross-reference labels must be unique across the book (Quarto resolves @fig-x to one target)
seen = {}
for d in ready:
    for lab in re.findall(r"\{#((?:fig|eq|tbl|sec)-[\w-]+)", (d / "index.qmd").read_text()):
        if lab in seen and seen[lab] != d.name:
            print(f"DUPLICATE label {lab}: {seen[lab]} and {d.name}")
        seen.setdefault(lab, d.name)

# 5. the road map (coursebook format) shows each chapter's description line
for d in ready:
    if not re.match(r"---\n(?:.*\n)*?description:", (d / "index.qmd").read_text()):
        print(f"NO description in {d.name}/index.qmd front matter (the road map needs one)")
