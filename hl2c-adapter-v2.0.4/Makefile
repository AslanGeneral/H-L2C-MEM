.PHONY: help install build-avx2 build-t4-cuda test verify-day1 smoke-all clean

PYTHON ?= python3
CXX ?= g++
NVCC ?= nvcc

help:
	@echo "H-L2C-Adapter v2.0.4 Makefile targets:"
	@echo "  make install       - Editable pip install (core package)"
	@echo "  make build-avx2    - Compile C++17 AVX2 VPSHUFB+VPSADBW LSH engine"
	@echo "  make build-t4-cuda - Compile Tesla T4 sm_75 out-of-GIL spin-poll bridge (requires CUDA)"
	@echo "  make test          - Run full 7-suite Gate D + BUG-01..10 + AVX2 verification"
	@echo "  make verify-day1   - Run Day-1 synthetic TPU and T4/LSH verifiers"
	@echo "  make smoke-all     - Run Stage A, Stage B, corpus indexer, and API server smoke tests"
	@echo "  make clean         - Remove compiled .so and __pycache__ artifacts"

install:
	$(PYTHON) -m pip install -e . --no-build-isolation

build-avx2:
	$(CXX) -O3 -std=c++17 -mavx2 -mbmi2 -fopenmp -fPIC -shared \
		cpp/avx2_lsh_index.cpp -o cpp/libhl2c_avx2_lsh.so

build-t4-cuda:
	$(NVCC) -O3 -arch=sm_75 -Xcompiler "-mavx2 -mbmi2 -fopenmp -fPIC -pthread" -shared \
		cpp/avx2_lsh_index.cpp cpp/t4_spinpoll_bridge.cu -o cpp/libhl2c_t4_bridge.so

test: build-avx2
	$(PYTHON) tests/test_gate_d_and_system.py
	$(PYTHON) tests/test_stress_and_real_paths.py

verify-day1: build-avx2
	$(PYTHON) scripts/day1_tpu_v5e8_verify.py --mode synthetic
	$(PYTHON) scripts/day1_t4_lsh_quant_verify.py --n-distractors 10000

smoke-all: build-avx2
	rm -rf /tmp/hl2c_smoke
	$(PYTHON) scripts/train_stage_a.py --mode synthetic --steps 2 --out-dir /tmp/hl2c_smoke/stage_a
	$(PYTHON) scripts/train_stage_b.py --mode synthetic --steps 2 --stage-a-ckpt /tmp/hl2c_smoke/stage_a/adapter_stage_a_final.pt --out-dir /tmp/hl2c_smoke/stage_b
	$(PYTHON) scripts/build_external_corpus_index.py --mode synthetic --n-chunks 64 --out-dir /tmp/hl2c_smoke/corpus
	$(PYTHON) scripts/export_and_serve.py --mode synthetic --adapter-ckpt /tmp/hl2c_smoke/stage_b/adapter_stage_b_final.pt --corpus-dir /tmp/hl2c_smoke/corpus --export-dir /tmp/hl2c_smoke/export --smoke-test
	rm -rf /tmp/hl2c_smoke

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -f cpp/libhl2c_avx2_lsh.so cpp/libhl2c_t4_bridge.so
