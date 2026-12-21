"""slamkit: the library the reader builds, one chapter at a time."""
import os

# One BLAS thread per process unless the caller chose a number. numpy and scipy each load their own OpenBLAS with a
# thread per core (63 threads in one process here); the chapters run many processes and pool workers at once, and
# slamkit's matrices are small, so those threads only contend. Measured on chapter 07's calibration under load: 1 thread
# 0.2-1.2 s, 4 threads 1.0-4.3 s, default 3.6-5.1 s, identical bits. Chapters that import numpy first still get the
# cap through threadpoolctl. ponytail: OPENBLAS/MKL only; OpenMP (torch, chapters 30-31) is left to the caller.
if "OPENBLAS_NUM_THREADS" not in os.environ and "MKL_NUM_THREADS" not in os.environ:
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1, user_api="blas")
    except ImportError:          # threadpoolctl comes with scikit-learn; without it only later imports are capped
        pass
