No check of this chapter has failed. Five things went wrong while it was made, and the text uses them.

- The first smoke run stopped before G4: the `compute-sanitizer` that the Linux distribution installs could not find its
  injection library. The lab now takes the first copy that starts, here the one of CUDA 12.2 (@sec-gpu-disagree)
- The first draft said that most residuals of BAL 21-11315 are too small to change the sum at its end. Counted, it is about a third
- The first draft expected the tests of the descriptor kernel to fail without its bounds check. They pass; only the memory checker finds it
- The first draft advised leaving solvers in `double` on the processor, reasoning from the ratio of 64 alone. Bundle adjustment in `double`
  then came out several times faster on the card, and the section was rewritten around the measured rates (@sec-gpu-double)
- The CPU side of the first timings used an OpenBLAS that takes this processor for one from 2004. All kernels were timed again with the
  right code, and every one keeps its bar; bundle adjustment falls from 10.4 to 7.8 times in that pair of runs (@sec-gpu-time)
