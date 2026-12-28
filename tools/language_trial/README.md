# The same two kernels in C, C++, Rust and Go

Which language should a compiled kernel of slamfoundry be written in? The rule is in `docs/native-kernels.md`: for each kernel the fastest one, where a language other than C++ has to be at least 1.2 times faster than C++. This folder holds the measurement for two kernels: the Jacobians of bundle adjustment (`ba.bal_blocks`) and Hamming distances.

Run `taskset -c 6 python tools/language_trial/compare.py 41` on an idle core. It needs gcc, g++, rustc and go, compiles into a temporary folder, checks every version against NumPy, GTSAM and OpenCV, and then times them in turn.

One thread, `-O3`, no fused multiply-add, baseline x86-64. Core 6 of an i9-13980HX, 2026-12-24, on a shared machine. Best of 41 calls in ms, as the range over three runs. The ratio is that run's time divided by the time of C++, so below 1 is faster.

| | BAL 21-11315 | ratio | BAL 16-22106 | ratio | Hamming 2000 x 2000 | ratio |
|---|---|---|---|---|---|---|
| C++ | 0.64 to 0.72 | 1 | 1.56 to 1.80 | 1 | 5.4 to 5.7 | 1 |
| C | 0.68 to 0.77 | 0.99 to 1.07 | 1.59 to 1.86 | 1.02 to 1.03 | 5.4 to 5.7 | 0.99 to 1.01 |
| Rust | 0.63 to 0.70 | 0.94 to 0.99 | 1.49 to 1.72 | 0.95 to 0.97 | 5.4 to 5.6 | 1.00 |
| Go | 0.93 to 1.03 | 1.39 to 1.46 | 2.17 to 2.33 | 1.30 to 1.39 | 5.6 to 6.0 | 1.02 to 1.05 |
| C++, plain loop | 0.76 to 0.87 | 1.16 to 1.22 | 1.85 to 1.99 | 1.11 to 1.19 | | |

An empty call through ctypes takes 0.6 to 0.7 microseconds in C, C++ and Rust and 2.5 to 2.9 in Go. That is nothing next to one call per iteration and too much for one call per point.

Conclusion: both kernels stay in C++. No language reaches 1.2.

Why they differ:

- Against the plain C++ loop Rust is 1.17 to 1.23 times faster (four earlier runs), right at the bar. LLVM works on two observations per instruction by itself and GCC 11 does not. Written out with a two-number vector type, C and C++ do the same and the gap closes. So this is a difference between compilers. slamfoundry has the plain loop, because the vector type saves only 0.1 ms of about 23 ms per iteration
- Go stays scalar: gccgo does not vectorise the loop and the language has no vector type. Two nil checks and the prologue of an exported function are left in it, and no bounds checks
- The first C++ version of Hamming copied each descriptor into an array and was 1.25 to 1.4 times slower than Rust. Loading the four words one by one closed the gap. The kernel in `slamfoundry/_native/features.cpp` took 1.7 times as long as it had to, because the width was not known to the compiler, and has been changed

Limits:

- Go is gccgo 1.16 here, which uses GCC's optimiser. The standard Go compiler was only tested on the search below
- Go's file is compiled with `-mpopcnt`, so it needs a processor that has it. The other three test for it at run time
- A Go library starts its own runtime inside the Python process, which is not safe after a fork
- For these two jobs C and C++ were not compiled with Clang, so the reason given for Rust's lead was read from the machine code, not isolated

## The nearest neighbours of a registration

`compare_tree.py` does the same for a search: the k-d tree of `slamfoundry/_native/tree.cpp` in C++ (`tree.cpp`), Rust and Go, line by line the same, and the C++ one with Clang as well. Every version first has to give SciPy's distances bit for bit. The numbers are in `docs/native-kernels.md`, "Which language".

- Clang was the one inside Zig 0.17.1 (Clang 22.1), set to plain x86-64, because Zig compiles for the machine it runs on otherwise
- Go was the standard compiler 1.19.13. The current release could not be downloaded here, so a newer Go may do better
- Rust's own selection of the median and that of the two C++ libraries differ. Building the tree is part of the time
