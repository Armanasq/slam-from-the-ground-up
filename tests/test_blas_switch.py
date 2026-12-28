"""The BLAS cap of slamfoundry/__init__.py and its switch. What threadpoolctl and the environment of a fresh process say is the answer: with
SLAMFOUNDRY_BLAS_THREADS=0 it is what they say without slamfoundry, without the switch every BLAS has one thread."""
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("threadpoolctl")
CODE = """
import json, os, numpy, scipy.linalg
from threadpoolctl import threadpool_info
def now():
    return [sorted(i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"),
            sorted((k, v) for k, v in os.environ.items() if k.endswith("_NUM_THREADS"))]
before = now()
import slamfoundry
print(json.dumps([before, now()]))
"""


def states(**env):
    clean = {k: v for k, v in os.environ.items() if not k.endswith("_THREADS")}
    out = subprocess.run([sys.executable, "-c", CODE], env={**clean, **env}, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def test_the_switch_leaves_the_process_as_it_was():
    before, after = states(SLAMFOUNDRY_BLAS_THREADS="0")
    assert after == before


def test_without_the_switch_every_blas_has_one_thread():
    _, (threads, env) = states()
    assert set(threads) == {1} and dict(env) == {"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def test_a_number_the_caller_chose_stands():
    before, after = states(OPENBLAS_NUM_THREADS="2")
    assert after == before
