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
  case $c in *36-exam*) [ -d "$SLAM_EXTRA/exam_key" ] || { echo "$c: skipped, needs the exam key"; continue; };; esac
  $PY -W error "$c" --smoke > /dev/null; s=$?
  $PY -W error "$c" | tail -1 | sed "s|^|$(dirname $c): |"; f=${PIPESTATUS[0]}
  [ $s -ne 0 ] || [ $f -ne 0 ] && status=1
done
for e in chapters/[0-9]*/exercise.py; do
  [ -f "$e" ] || continue
  case $e in *36-exam*) [ -d "$SLAM_EXTRA/exam_key" ] || continue;; esac
  $PY "$e" --reference | grep -q "^all agree" || { echo "$e: reference run does not agree"; status=1; }
done
$PY tools/collect_results.py
$PY tools/lint_prose.py > /dev/null || { $PY tools/lint_prose.py | tail -5; status=1; }
$PY tools/check_snippets.py | tail -1; $PY tools/check_snippets.py > /dev/null || status=1
quarto render --to html 2>&1 | grep -iE "warn|error" && status=1
exit $status
