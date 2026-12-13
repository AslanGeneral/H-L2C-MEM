"""Unified Single-Command Test Runner for H-L2C v2.2 ($0 GPU, CPU-Executable).

Executes every test suite inside hl2c-v2.2/tests/ plus the end-to-end Kaggle consumer smoke test:
  1. tests/test_v22_cpu.py            (KIVI INT8/INT4, smooth page_size=64, Pre-RoPE, Fair SDPA, Early-Exit #19, Ext-3K alignment)
  2. tests/test_v22_fast_cpu.py       (FastContiguousKIVICache zero-loop parity, 2x DeltaNet BF16, causal freeze hook)
  3. tests/test_forensic_invariants.py (BBox Admissibility Theorem on real 3,017 parents, KIVI outlier SNR, retention math)
  4. kaggle/kaggle_t4_cal_suite.py --cpu-smoke (unpacked archive & adapter_v204_fp16.pt + eval JSON schemas)
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time


def main() -> int:
    tests_dir = Path(__file__).resolve().parent
    v22_root = tests_dir.parent
    ws_root = v22_root.parent

    suites = [
        ("v2.2 Core KV & Sub-DAG Invariants", [sys.executable, str(tests_dir / "test_v22_cpu.py")]),
        ("FastContiguous KIVI & DeltaNet Hooks", [sys.executable, str(tests_dir / "test_v22_fast_cpu.py")]),
        ("Forensic Math & BBox Admissibility", [sys.executable, str(tests_dir / "test_forensic_invariants.py")]),
        ("Turing sm_75 WY DeltaNet & Batched Decode", [sys.executable, str(tests_dir / "test_turing_sm75_cpu.py")]),
        ("SOTA KV Baselines (SnapKV / H2O / Quest / ArkVale)", [sys.executable, str(tests_dir / "test_baselines_kv_cpu.py")]),
        (
            "Consumer Archive & Kaggle Runner Smoke",
            [sys.executable, str(v22_root / "kaggle" / "kaggle_t4_cal_suite.py"), "--work-dir", str(ws_root), "--cpu-smoke"],
        ),
    ]

    passed = 0
    t_all = time.perf_counter()
    for name, cmd in suites:
        t0 = time.perf_counter()
        print(f"=== Running: {name} ===")
        proc = subprocess.run(cmd, cwd=str(ws_root), capture_output=True, text=True)
        dt = time.perf_counter() - t0
        if proc.stdout.strip():
            print(proc.stdout.strip())
        if proc.returncode != 0:
            print(f"FAILED [{name}] (exit={proc.returncode}, {dt:.2f}s):")
            print(proc.stderr)
            return proc.returncode
        print(f"PASS [{name}] ({dt:.2f}s)\n")
        passed += 1

    print(f"ALL {passed}/{len(suites)} H-L2C v2.2 TEST SUITES PASSED in {time.perf_counter() - t_all:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
