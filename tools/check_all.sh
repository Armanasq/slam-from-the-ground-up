#!/usr/bin/env bash
# Re-run every check, smoke first, then build the book. Exit status is non-zero if a pre-registered check fails;
# chapters with open failures (LEDGER.md) are expected to fail until the owner closes them.
set -u
cd "$(dirname "$0")/.."
source .env.local
PY=.venv/bin/python
$PY -W error tools/smoke_install.py || exit 1
$PY -m pytest -q || exit 1
status=0
for c in chapters/[0-9]*/validate.py; do
  $PY -W error "$c" --smoke > /dev/null; s=$?
  $PY -W error "$c" | tail -1 | sed "s|^|$(dirname $c): |"; f=${PIPESTATUS[0]}
  [ $s -ne 0 ] || [ $f -ne 0 ] && status=1
done
$PY tools/collect_results.py
quarto render --to html 2>&1 | grep -iE "warn|error" && status=1
exit $status
