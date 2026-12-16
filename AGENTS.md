# AGENTS.md for SLAM/course

Rules for any agent working here, in addition to `~/project/AGENTS.md`.

- Every number in a chapter comes from that chapter's `results.json` through `{{< var chNN.key >}}`. Never type a
  measured number into the text.
- Checks in `validate.py` are written before the first run and never changed after a failure. A failure is recorded
  in `LEDGER.md` with the test that found its cause. Only the owner closes an open failure.
- Smoke first: `validate.py --smoke` uses the real data and code with fewer frames, never fewer runs of a statistic.
- Every claim from a source carries a citation with a PDF page, and the passage was read, not taken from memory or a
  search snippet. Sources live in `../kb/` and are listed in `../kb/sources.yaml`.
- No copying of book text or figures (Gao's text is GPL-3; the SLAM Handbook forbids reproduction).
- Hard-coded paths: none. Data and the devkit come from `.env.local`.
- Commits only when the owner asks, with his identity and no AI attribution.
