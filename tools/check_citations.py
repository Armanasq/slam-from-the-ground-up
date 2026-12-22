"""Check that each recorded citation is on the page it names. Usage: python tools/check_citations.py [chapters/NN-slug ...]

Each chapter may hold citations.tsv, one line per citation added or re-read, tab-separated:
    bibkey  kb_id  pdf_page  quote  claim
- quote: 4 to 20 consecutive words copied from that page of the source (not from memory)
- claim: the words of the chapter it supports, short
A row passes when the quote is on that PDF page of the file kb_id names (kb/papers/ID/SOURCE.yaml or kb/sources.yaml),
the key is in references.bib or the chapter's refs.bib, and index.qmd cites the key with that page. A quote of "SCAN"
marks a page read as an image; it is counted apart and never as verified. Needs ../kb and pdftotext, so it is not in CI."""
import re
import subprocess
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT.parent / "kb"


@lru_cache
def sources():
    out = {s["id"]: ROOT.parent / s["path"] for s in yaml.safe_load((KB / "sources.yaml").read_text())
           if "path" in s}
    for y in KB.glob("papers/*/SOURCE.yaml"):
        for s in yaml.safe_load_all(y.read_text()):
            for e in s if isinstance(s, list) else [s]:
                if e and "file" in e:
                    out[e.get("id", y.parent.name)] = y.parent / e["file"]
    for d in KB.glob("papers/*"):               # folders with one PDF and no SOURCE.yaml
        pdfs = list(d.glob("*.pdf"))
        if len(pdfs) == 1:
            out.setdefault(d.name, pdfs[0])
    return out


def norm(s):
    s = unicodedata.normalize("NFKD", s).lower()
    return re.sub(r"[^a-z0-9]", "", s)          # drops hyphenation, line breaks, ligature and accent differences


@lru_cache
def page_text(path, page):
    if path.suffix.lower() != ".pdf":
        return norm(path.read_text(errors="replace"))
    return norm(subprocess.run(["pdftotext", "-f", str(page), "-l", str(page), str(path), "-"],
                               capture_output=True, text=True, check=True).stdout)


def cited_pages(qmd, key):
    pages = set()
    for loc in re.findall(rf"@{re.escape(key)}(?![\w-])((?:,[^;\]@]*)?)", qmd):
        for a, b in re.findall(r"(\d+)(?:\s*[-\u2013]+\s*(\d+))?", loc):
            pages |= set(range(int(a), int(b or a) + 1)) if int(b or a) - int(a) < 100 else {int(a)}
    return pages


def check(row, qmd, keys):
    """'' if the row holds, 'SCAN', or the reason it fails."""
    if len(row) != 5:
        return f"{len(row)} columns, not 5"
    key, sid, page, quote, _ = row
    if key not in keys:
        return "key in no bibliography"
    if sid not in sources():
        return f"unknown kb id {sid}"
    if not sources()[sid].exists():
        return f"no file {sources()[sid]}"
    if int(page) not in cited_pages(qmd, key):
        return f"index.qmd does not cite {key} with page {page}"
    if quote == "SCAN":
        return "SCAN"
    if not 4 <= len(quote.split()) <= 20:
        return f"quote of {len(quote.split())} words, not 4 to 20"
    return "" if norm(quote) in page_text(sources()[sid], int(page)) else f"quote not on page {page} of {sid}"


def main(dirs):
    bib = set(re.findall(r"@\w+\{([^,\s]+),", (ROOT / "references.bib").read_text()))
    ok = scan = bad = 0
    for d in dirs or sorted(p.parent for p in ROOT.glob("chapters/*/citations.tsv")):
        d = Path(d).resolve()
        rb = d / "refs.bib"
        keys = bib | set(re.findall(r"@\w+\{([^,\s]+),", rb.read_text()) if rb.exists() else [])
        qmd = "\n".join(f.read_text() for f in sorted(d.glob("*.qmd")))
        for n, line in enumerate((d / "citations.tsv").read_text().splitlines(), 1):
            if not line.strip() or line.startswith("#"):
                continue
            r = check([c.strip() for c in line.split("\t")], qmd, keys)
            ok += r == ""; scan += r == "SCAN"; bad += r not in ("", "SCAN")
            if r not in ("", "SCAN"):
                print(f"{d.name}/citations.tsv:{n}: {r}")
    print(f"{ok} verified, {scan} read as images, {bad} failed")
    return bad


if __name__ == "__main__":
    sys.exit(bool(main(sys.argv[1:])))
