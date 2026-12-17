"""Flag the writing-rule violations a script can see in chapter text. Usage: python tools/lint_prose.py [files...]
Exit 1 if anything is found. It checks prose only: code cells, math and raw HTML are skipped. Passing it is necessary,
not sufficient; the \"Writing\" section of AUTHORING.md still applies to everything it cannot see."""
import re, sys
from pathlib import Path

BANNED = r"""moreover|furthermore|additionally|in addition(?=,)|it is (also )?(important|worth) (to note|noting)|delve|crucial|pivotal|
seamless(ly)?|holistic|multifaceted|synerg\w+|tapestry|realm|landscape of|underscore[sd]?|showcase[sd]?|cutting[- ]edge|game[- ]changer|
unlock(s|ing)?|empower\w*|leverag\w+|at its core|key takeaway|in conclusion|in summary|not only .{1,60} but also|not merely|
plays a (key|vital|crucial) role|a testament to|ever[- ]evolving|navigat(e|ing) the complexit|dive (deep|into)|let's dive|
it's worth|robust(ness)? and (scalable|efficient)|state[- ]of[- ]the[- ]art solution|revolutioni[sz]\w*|paradigm shift|fundamentally|
intricate|meticulous\w*|foster\w*|commendable|notably|essentially(?=,)|overall(?=,)|it is clear that|studies have shown|
has (gained|attracted) (significant |considerable )?attention|may potentially|could potentially|remains? (largely )?underexplored|
pave[sd]? the way|a (wide|broad) (range|variety) of|a novel|serves as a|stands as|in today's|ensur(e|es|ing) that|
valuable insights?|deeper understanding|comprehensive (overview|understanding|guide)"""
RULES = [
    (re.compile(r"—"), "em dash"),
    (re.compile(r"\s–\s"), "spaced en dash used as a dash"),
    (re.compile(r"^\s*([-*+]|\d+\.)\s.*[^.]\.\s*$"), "list item ends with a full stop"),
    (re.compile(r"^\s*([-*+]|\d+\.)?\s*\*\*[^*]+\*\*\s*[:.—-]"), "bold lead-in"),
    (re.compile(r"\b(" + BANNED.replace("\n", "") + r")\b", re.I), "machine-style phrase"),
    (re.compile(r"!{1}\s|!$"), "exclamation mark"),
    (re.compile(r",\s(highlighting|underscoring|demonstrating|showcasing|emphasi[sz]ing|illustrating|reflecting|indicating|suggesting|confirming|revealing)\b", re.I),
     "interpretation in a trailing -ing clause"),
]


def prose_lines(text):
    fence = None; math = False
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        m = re.match(r"^(`{3,}|~{3,})", s)
        if m:
            fence = None if fence and s.startswith(fence) and s == fence else (fence or m.group(1))
            continue
        if fence:
            continue
        if s.startswith("$$"):
            math = not math if s.count("$$") == 1 else math
            continue
        if math or s.startswith(("<", "|", "#|", ":::")):
            continue
        yield i, re.sub(r"`[^`]*`|\$[^$]*\$|\{\{<[^>]*>\}\}", "", line)


def main(files):
    n = 0
    for f in files:
        for i, line in prose_lines(Path(f).read_text()):
            for rx, what in RULES:
                if rx.search(line):
                    print(f"{f}:{i}: {what}: {line.strip()[:110]}"); n += 1
    print(f"{n} finding(s) in {len(files)} file(s)")
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or sorted(str(p) for p in Path(__file__).resolve().parents[1].glob("chapters/*/index.qmd"))))
