# Matrix Multiplication Optimizer (C++)

Step-by-step optimization of single-precision matrix multiplication `C = A * B`
(square, row-major), measuring what each hardware-aware change buys you.

| Version | Idea | Hardware concept |
|---|---|---|
| `1_naive` | i-j-k triple loop | B is read down a column: stride N, poor spatial locality |
| `2_reorder` | i-k-j loop order | All matrices read row-wise: stride 1, cache lines fully used |
| `3_tiled` | Blocking in BS x BS tiles | Temporal locality: a tile stays in cache and is reused |
| `4_tiled_omp` | OpenMP over row tiles | Multi-core parallelism (each thread owns different rows of C, no races) |
| `5_avx2_omp` | AVX2 + FMA, 4 YMM accumulators | SIMD (8 floats/instr), FMA, register blocking (C stays in registers across k) |
| `6_openblas` | OpenBLAS `cblas_sgemm` (optional) | A production library as the yardstick for your own code |

## Build and run

Everything is C++ plus a Makefile (needs g++ and make; Linux or WSL).

```bash
make                       # builds build/matmul_avx2 and build/report (needs AVX2+FMA: grep avx2 /proc/cpuinfo)
make portable              # versions 1-4 only, no AVX2
make run GHZ=3.5           # benchmark -> results/results.csv (GHZ is optional, gives the pct_peak column)
make report                # speedup table + results/gflops.svg (open the .svg in a browser)
make sweep GHZ=3.5         # block-size sweep -> results/sweep.csv
make profile N=512         # cache counters per version (perf, or valgrind if perf is missing)

# optional: compare with OpenBLAS
sudo apt install libopenblas-dev
make run-blas GHZ=3.5      # same as run, plus version 6_openblas
```

Options: `./build/matmul_avx2 -n 256,512,1024 -b 64 -r 3 -t 4 -s`
(`-n` sizes, `-b` tile size, `-r` repetitions, best is kept, `-t` threads, `-s` skip naive,
`-g` clock in GHz for pct_peak, `-w` block sizes for the sweep).

Every version is checked against the `2_reorder` result; the last CSV column is the
max error normalised by the largest value (about 1e-7 is float rounding).

## Sample results

Measured in a 2-core cloud sandbox (shared, so noisy), `-O3 -mavx2 -mfma`, block 64, best of 3.
**Run it on your own machine and use your own numbers in interviews.**

| N=1024 | naive | reorder | tiled | tiled+OMP | AVX2+OMP | OpenBLAS |
|---|---|---|---|---|---|---|
| GFLOPS | 0.32 | 10.6 | 15.7 | 30.5 | 85.7 | 190 |
| vs naive | 1x | 33x | 49x | 95x | 267x | 592x |

So my AVX2 kernel reaches roughly 45% of OpenBLAS here. The remaining gap is what a real GEMM does
and this project does not: packing tiles into contiguous buffers, a larger register-blocked micro-kernel,
prefetching, and tuning to L1/L2/L3 sizes. That gap is a good thing to explain, not hide.

Cachegrind (N=512, `make profile`): L1 data-cache misses drop from about 135 M (naive) to about
8.6 M (reorder), roughly 15x fewer. This is the main reason for the first big jump.

Block-size sweep (N=1024, `make sweep`): tile 16 is clearly too small (loop overhead dominates, AVX2 version
about 9 GFLOPS); 32 to 128 are close (about 57 to 59 GFLOPS); 256 starts to fall off as the tile no longer fits
comfortably in L1/L2. Check where the best tile lands on your CPU and explain it with your cache sizes (`lscpu`).

Chart: `results/gflops.svg`. Speedup table: `make report`.

## How to read pct_peak

`pct_peak = measured GFLOPS / (GHz x 32 FLOP/cycle x threads)`. The 32 assumes AVX2 with 2 FMA units per core
(8 floats x 2 ops x 2 units), which is right for AMD Zen 2/3/4 and most recent Intel desktop cores.

- Use your real sustained clock, not the base clock (check with `lscpu` or a monitoring tool while it runs).
- Use physical cores: pass `-t <physical cores>`, since hyperthreads share the FMA units.
- If pct_peak comes out above 100%, your assumption is off. In my sandbox OpenBLAS shows about 129% because that
  Xeon has AVX-512 (twice the width) and runs above the 2.3 GHz I typed in. Explaining a number like this
  is exactly the kind of analysis interviewers like.

## Things worth understanding (interview material)

- **Why is naive at N=1024 so slow (0.29 GFLOPS)?** Column access with a power-of-two stride
  (4096 bytes) maps many B elements to the same cache sets (conflict misses) and misses the TLB too.
- **Why does tiling not always beat reorder?** At small N the working set already fits in L2.
  Tiling pays off when a full row sweep of B no longer fits in cache. At N=512 cachegrind
  shows reorder and tiled have similar D1 misses. Try N=2048 or 4096 (`-n 2048 -s`) and
  different block sizes (`-b 32/64/128/256`).
- **Why was my first AVX2 version slower than the auto-vectorised one?** It loaded and stored C
  on every k iteration. Keeping 4 accumulators in registers for the whole k-loop (register
  blocking) removed that traffic. This is the core idea of real GEMM micro-kernels.
- **Why is the result still below OpenBLAS and peak?** Peak = cores x clock x FLOPs/cycle (AVX2 FMA: 32 single-precision
  FLOPs/cycle/core). Libraries such as MKL/OpenBLAS also pack tiles into contiguous buffers,
  use larger micro-kernels, prefetch, and tune for L1/L2/L3 sizes.
- **Compute-bound or memory-bound?** Matrix multiplication does 2N^3 FLOPs on 3N^2 data, so arithmetic intensity grows
  with N (about N/6 FLOP/byte if each matrix moves once). Good blocking makes it compute-bound; the naive version
  behaves as if it were memory-bound.
- **Is it correct under threads?** Yes, because each thread writes disjoint rows of C.

## Ideas to extend (pick one or two)

1. Sweep block size for several N, not just 1024, and plot the best one per N.
2. Pack B tiles into a contiguous buffer before the inner loops.
3. Transpose B once so that the naive dot-product version reads both operands row-wise; compare.
4. Add thread-scaling plot (1, 2, 4, 8 threads), and discuss memory-bandwidth limits.
5. Compare against Eigen too, or against AMD AOCL-BLAS if you can install it (only mention it on your resume once you have run it).
6. Compile with `-O0` / `-O2` / `-O3` / `-march=native`, and inspect assembly with `g++ -S` to see the vectorised loop.

## Layout

```
src/matmul.cpp   all 5 versions + benchmark harness
src/report.cpp   reads the CSV, prints speedup table, writes the SVG chart
Makefile         build / run / report / sweep / profile targets
results/         sample CSVs, SVG chart, cache stats
```
