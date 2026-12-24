"""Words of the PDF that lie past the edge of their page, where nobody can read them. Exit code 1 if there are any.
Usage: python tools/check_pdf.py [_pdf/SLAM-from-the-Ground-Up.pdf]. Needs pdftotext (poppler-utils)."""
import re
import subprocess
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "_pdf/SLAM-from-the-Ground-Up.pdf"
page, width, lost = 0, 0.0, []
for line in subprocess.run(["pdftotext", "-bbox", path, "-"], capture_output=True, text=True, check=True).stdout.splitlines():
    if m := re.search(r'<page width="([\d.]+)"', line):
        page, width = page + 1, float(m[1])
    elif (m := re.search(r'xMax="([\d.]+)".*?>(.*)</word>', line)) and float(m[1]) > width:
        lost.append((page, m[2]))
assert page, "no page was read"
for p, word in lost[:20]:
    print(f"page {p}: {word}")
print(f"{len(lost)} word(s) past the edge on {len({p for p, _ in lost})} of {page} pages")
sys.exit(1 if lost else 0)
