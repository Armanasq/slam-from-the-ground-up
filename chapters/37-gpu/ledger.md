No check of this chapter has failed. Three things went wrong while it was made, and the text uses them.

- The first smoke run stopped before G4: the `compute-sanitizer` that the Linux distribution installs could not find its
  injection library. The lab now takes the first copy that starts, here the one of CUDA 12.2 (@sec-gpu-disagree)
- The first draft said that most residuals of BAL 21-11315 are too small to change the sum at its end. Counted, it is about a third
- The first draft expected the tests of the descriptor kernel to fail without its bounds check. They pass; only the memory checker finds it
