CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fopenmp
SRC = src/matmul.cpp
N   ?= 512
GHZ ?=
GFLAG = $(if $(GHZ),-g $(GHZ),)

all: build/matmul_avx2 build/report

build:
	mkdir -p build

# full build: versions 1-5 (needs AVX2+FMA CPU: grep avx2 /proc/cpuinfo)
build/matmul_avx2: build $(SRC)
	$(CXX) $(CXXFLAGS) -mavx2 -mfma $(SRC) -o $@

# portable build: versions 1-4 only
build/matmul: build $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o $@

portable: build/matmul

build/report: build src/report.cpp
	$(CXX) -O2 -std=c++17 src/report.cpp -o $@

# build with OpenBLAS comparison (version 6). Install first: sudo apt install libopenblas-dev
build/matmul_blas: build $(SRC)
	$(CXX) $(CXXFLAGS) -mavx2 -mfma -DUSE_OPENBLAS $(SRC) -o $@ -lopenblas

blas: build/matmul_blas

# run benchmarks -> results/results.csv   (optional: make run GHZ=3.5 to get the pct_peak column)
run: build/matmul_avx2
	./build/matmul_avx2 -n 128,256,512,1024 -b 64 -r 3 $(GFLAG) | tee results/results.csv

# same, but including OpenBLAS
run-blas: build/matmul_blas
	./build/matmul_blas -n 128,256,512,1024 -b 64 -r 3 $(GFLAG) | tee results/results.csv

# block-size sweep -> results/sweep.csv
sweep: build/matmul_avx2
	./build/matmul_avx2 -n 1024 -r 3 -w 16,32,64,128,256 $(GFLAG) | tee results/sweep.csv

# speedup table + results/gflops.svg (open the .svg in a browser)
report: build/report
	./build/report results/results.csv results/gflops.svg

# cache profiling: one binary per version, run with perf (or valgrind if perf is missing)
profile:
	@for v in 1 2 3 4 5; do \
	  $(CXX) $(CXXFLAGS) -mavx2 -mfma -DONLY=$$v $(SRC) -o build/mm_v$$v || exit 1; \
	done
	@rm -f results/cache_stats.txt
	@for v in 1 2 3 4 5; do \
	  echo "=== version $$v (N=$(N)) ===" | tee -a results/cache_stats.txt; \
	  if command -v perf >/dev/null 2>&1; then \
	    perf stat -e cycles,instructions,cache-references,cache-misses,L1-dcache-load-misses ./build/mm_v$$v -n $(N) -r 1 2>&1 | tee -a results/cache_stats.txt; \
	  elif command -v valgrind >/dev/null 2>&1; then \
	    valgrind --tool=cachegrind --cache-sim=yes --cachegrind-out-file=/dev/null ./build/mm_v$$v -n $(N) -r 1 2>&1 | grep -E "D1  misses|LLd misses|D   refs" | tee -a results/cache_stats.txt; \
	  else echo "install perf or valgrind (sudo apt install valgrind)"; break; fi; \
	done

clean:
	rm -rf build

.PHONY: all portable blas run run-blas sweep report profile clean
