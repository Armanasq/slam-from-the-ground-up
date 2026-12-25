"""tools/planted_faults.json still fits the code: every line that a fault replaces exists exactly once."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_fault_can_be_planted():
    for fault in json.loads((ROOT / "tools/planted_faults.json").read_text()):
        for name, right, wrong in fault["edits"]:
            assert (ROOT / "slamfoundry" / name).read_text().count(right) == 1, (fault["id"], name)
            assert right != wrong
