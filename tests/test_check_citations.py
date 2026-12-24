"""tools/check_citations.py on rows with a known answer (page 8 of Triggs et al. read by hand)."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("yaml", reason="the extra `check` is not installed")
TOOL = Path(__file__).resolve().parents[1] / "tools" / "check_citations.py"
spec = importlib.util.spec_from_file_location("check_citations", TOOL)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
QMD = "a claim [@triggs2000bundle, pdf\np. 8], [@other2000, pp. 40--42; @third2001]."
KEYS = {"triggs2000bundle", "other2000"}
Q = "it provides a natural model preference ordering"


def test_pages_cited():
    assert c.cited_pages(QMD, "triggs2000bundle") == {8}
    assert c.cited_pages(QMD, "other2000") == {40, 41, 42}
    assert c.cited_pages(QMD, "third2001") == set()


@pytest.mark.skipif(not (c.KB / "papers/TRIGGS-2000").exists(), reason="the knowledge base is not on this machine")
@pytest.mark.parametrize("row, want", [
    (["triggs2000bundle", "TRIGGS-2000", "8", Q, "x"], ""),
    (["triggs2000bundle", "TRIGGS-2000", "8", "SCAN", "x"], "SCAN"),
    (["triggs2000bundle", "TRIGGS-2000", "9", Q, "x"], "does not cite"),
    (["triggs2000bundle", "TRIGGS-2000", "8", "it provides a natural model selection ordering", "x"], "quote not on page"),
    (["triggs2000bundle", "TRIGGS-2000", "8", "cost function", "x"], "2 words"),
    (["nokey", "TRIGGS-2000", "8", Q, "x"], "no bibliography"),
    (["triggs2000bundle", "NOPE", "8", Q, "x"], "unknown kb id"),
])
def test_rows(row, want):
    got = c.check(row, QMD, KEYS)
    assert (got == want) if want in ("", "SCAN") else (want in got)


@pytest.mark.skipif(not (c.KB / "papers/TRIGGS-2000").exists(), reason="the knowledge base is not on this machine")
def test_right_quote_on_the_wrong_page():
    q = QMD.replace("p. 8", "p. 9")
    assert "quote not on page 9" in c.check(["triggs2000bundle", "TRIGGS-2000", "9", Q, "x"], q, KEYS)
