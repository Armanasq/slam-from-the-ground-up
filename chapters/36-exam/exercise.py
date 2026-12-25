"""Chapter 36: the exam's self-check harness. It does not help you solve anything; it grades what you hand in.

    python chapters/36-exam/exercise.py --task N [--dir DIR]     grade your answer to task N (files in DIR)
    python chapters/36-exam/exercise.py --reference              grade the pilot's answers (needs the key)

DIR defaults to chapters/36-exam/submission. The files, as the chapter's "What you hand in" lists them:
  task1.json, task2_poses.txt, task3_traj.txt + task3.json, task4.json, task5.md
Tasks 2 and 3 need no key: their references are computed here from public data (GTSAM and the EuRoC ground truth).
Tasks 1 and 4 need the answer key ($SLAM_EXTRA/exam_key/key.json, not in the repository); without it the harness
says so and stops. Task 5 is graded by a person with the rubric in the chapter.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXTRA = Path(os.environ["SLAM_EXTRA"])
KEYDIR = EXTRA / "exam_key"
os.environ["SLAM_EUROC"] = str(EXTRA / "euroc_heldout")
sys.path.insert(0, str(HERE.parents[1]))
import numpy as np                                                    # noqa: E402
from slamfoundry import datasets, exam                                    # noqa: E402

TOL = json.loads((HERE / "tolerances.json").read_text())


def key():
    if not (KEYDIR / "key.json").exists():
        return None
    committed = json.loads((HERE / "key_digest.json").read_text())
    return exam.open_key(KEYDIR / "key.json", {k: v for k, v in committed.items() if k.startswith("task")})


def grade(task, d, K):
    """Rows for one task, or None when the task needs the key and there is none."""
    tg, Tg, _ = datasets.euroc_groundtruth("V1_02_medium")
    if task == 1:
        if K is None:
            return None
        t, T = exam.read_tum(HERE / "exam-data" / "task1_estimate.txt")
        return exam.grade_task1(json.loads((d / "task1.json").read_text()), K["task1"], t, T, tg, Tg, TOL["task1"])
    if task == 2:
        e = exam.read_edges(EXTRA / "exam" / "CSAIL.g2o")
        x_ref, F_ref, _ = exam.task2_reference(e)
        return exam.grade_task2(np.loadtxt(d / "task2_poses.txt")[:, 1:], e, x_ref, F_ref, TOL["task2"])
    if task == 3:
        t, T = exam.read_tum(d / "task3_traj.txt")
        mode = json.loads((d / "task3.json").read_text())["mode"]
        return exam.grade_task3(t, T, mode, tg, Tg, TOL["task3"])
    if task == 4:
        if K is None:
            return None
        return exam.grade_task4(json.loads((d / "task4.json").read_text()), K["task4"]["labels"], TOL["task4"])
    raise ValueError(task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--dir", default=str(HERE / "submission"))
    ap.add_argument("--reference", action="store_true")
    a = ap.parse_args()
    K = key()
    if a.reference:
        if K is None:
            print(f"--reference grades the pilot's answers, which are kept with the answer key in {KEYDIR}; the key is "
                  "not in the repository, so this run cannot agree. Tasks 2 and 3 grade without it: use --task 2 or 3.")
            return 2
        ok_all = True
        for task in (1, 2, 3, 4):
            rows = grade(task, KEYDIR / "pilot", K)
            print(f"task {task}\n{exam.table(rows)}\n")
            ok_all &= exam.passed(rows, task)
        g5 = json.loads((KEYDIR / "pilot" / "task5_grade.json").read_text())
        n5 = sum(g5[k] for k in ("assumptions", "data", "claimed_number", "failure_condition"))
        print(f"task 5: the pilot's answer scored {n5} of 4 by the rubric (graded by hand)")
        ok_all &= n5 >= TOL["task5"]["need"]
        print("all agree" if ok_all else "some pilot answers fail: read the ledger")
        return 0 if ok_all else 1
    if a.task is None:
        ap.error("give --task N or --reference")
    if a.task == 5:
        print("Task 5 is graded by a person: four items, 0 or 1 each (assumptions, data, claimed number with its page, "
              "one failure condition with its mechanism and page); a pass needs all four. See the chapter's rubric.")
        return 0
    rows = grade(a.task, Path(a.dir), K)
    if rows is None:
        print(f"task {a.task} is graded against the answer key ({KEYDIR}/key.json), which is not on this machine. "
              "Send your files to whoever holds it, or wait for the key to be published.")
        return 2
    print(exam.table(rows))
    print(f"task {a.task}: {'PASS' if exam.passed(rows, a.task) else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
