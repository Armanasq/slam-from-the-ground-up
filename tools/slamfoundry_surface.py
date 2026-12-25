import re, sys, pathlib, collections
root = pathlib.Path(sys.argv[1])
use = collections.defaultdict(lambda: collections.defaultdict(set))  # module -> name -> chapters
for f in list(root.rglob("*.py")) + list(root.rglob("*.qmd")):
    if "_book" in f.parts: continue
    s = f.read_text(errors="ignore")
    ch = f.relative_to(root).parts[0][:2]
    alias = {}
    for m in re.finditer(r"from slamfoundry import ([^\n#]+)", s):
        for part in m.group(1).replace("(", "").replace(")", "").split(","):
            p = part.split()
            if not p: continue
            alias[p[-1]] = p[0]
    for m in re.finditer(r"from slamfoundry\.(\w+) import ([^\n#]+)", s):
        for part in m.group(2).replace("(", "").replace(")", "").split(","):
            p = part.split()
            if p: use[m.group(1)][p[0]].add(ch)
    for m in re.finditer(r"import slamfoundry\.(\w+)(?: as (\w+))?", s):
        alias[m.group(2) or ("slamfoundry." + m.group(1))] = m.group(1)
    for a, mod in alias.items():
        for m in re.finditer(r"(?<![\w.])" + re.escape(a) + r"\.(\w+)", s):
            use[mod][m.group(1)].add(ch)
tot = 0
for mod in sorted(use):
    names = use[mod]; tot += len(names)
    print(f"{mod} ({len(names)}): " + ", ".join(f"{n}[{','.join(sorted(c))}]" for n, c in sorted(names.items())))
print("TOTAL distinct names", tot)
