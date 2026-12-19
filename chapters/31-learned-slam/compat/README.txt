What chapter 31 needed to run DPVO (commit 0ac95b6, unchanged) on this machine, and why. See ledger.md entry 1.

The DPVO venv at $SLAM_EXTRA/dpvo/venv was empty (no torch), and the course rules allow no installs. The runs use an
existing Python that already has torch 2.12 (CUDA 13.0), einops, yacs, numba and scipy: DPVO_PYTHON=~/.venv/bin/python.

1. Build DPVO's three CUDA extensions out of tree (nothing is written into the DPVO tree):
     cd $SLAM_EXTRA/dpvo/DPVO     # COURSE is the course folder
     CPATH=/usr/include/eigen3 CUDA_HOME=/usr/local/cuda-13.3 TORCH_CUDA_ARCH_LIST=8.9 \
     NVCC_APPEND_FLAGS="-include $COURSE/chapters/31-learned-slam/compat/dispatch_compat.h" \
     CFLAGS="-include $COURSE/chapters/31-learned-slam/compat/dispatch_compat.h" \
     $DPVO_PYTHON setup.py build_ext --build-lib $SLAM_EXTRA/dpvo/runs/ch31/build --build-temp /tmp/dpvo-build
   - CPATH: the repository's thirdparty/eigen-3.4.0 is missing; the system Eigen 3 is used instead
   - dispatch_compat.h: torch 2.12 removed the AT_DISPATCH overload that accepts tensor.type(); the header restores it
2. DPVO_PYTHONPATH=$SLAM_EXTRA/dpvo/runs/ch31/build:<this folder>
   - torch_scatter.py: scatter_sum and scatter_softmax from torch's own index_add_ and scatter_reduce (check S1)
   - pypose/: a placeholder; DPVO imports pypose for loop closure only, which these runs do not use
3. Then: python chapters/31-learned-slam/run_dpvo.py --runs 5 [--smoke]
