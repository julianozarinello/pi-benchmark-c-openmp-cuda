CC = gcc
NVCC = nvcc
CPPFLAGS = -Iinclude
CFLAGS = -O3 -std=c11 -Wall -Wextra -Wpedantic
OMPFLAGS = -fopenmp
# Sobrescreva conforme a GPU: make cuda CUDA_ARCH=sm_86
CUDA_ARCH = sm_75
NVCCFLAGS = -O3 -std=c++14 -arch=$(CUDA_ARCH)
LDLIBS = -lm

.PHONY: all cuda test test-cuda clean
all: build/pi-bench
cuda: build/pi-bench-cuda

build:
	mkdir -p $@

build/cpu.o: src/cpu.c include/pi.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) -c $< -o $@

build/main.o: src/main.c include/pi.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) -c $< -o $@

build/main-cuda.o: src/main.c include/pi.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) -DPI_WITH_CUDA -c $< -o $@

build/cuda.o: src/cuda.cu include/pi.h | build
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -DPI_WITH_CUDA -c $< -o $@

build/pi-bench: build/main.o build/cpu.o
	$(CC) $(CFLAGS) $(OMPFLAGS) $^ $(LDLIBS) -o $@

build/pi-bench-cuda: build/main-cuda.o build/cpu.o build/cuda.o
	$(NVCC) $(NVCCFLAGS) -Xcompiler=$(OMPFLAGS) $^ $(LDLIBS) -o $@

test: all
	python3 tests/test_benchmark.py build/pi-bench
	python3 tests/test_collection.py

# Requer GPU e driver; valida também reduções com vários blocos.
test-cuda: cuda
	python3 tests/test_benchmark.py build/pi-bench-cuda --cuda

clean:
	rm -rf build
