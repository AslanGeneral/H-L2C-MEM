"""Master Orchestrator for Dual-GPU Kaggle T4 x2 (or Single-GPU Fallback) IEEE CAL Suite.

1. Logs GPU inventory & PyTorch/Transformers environment.
2. Downloads Qwen/Qwen3.5-2B ONCE into --model-dir BEFORE spawning workers (prevents HF download races).
3. If >= 2 GPUs: spawns GPU 0 (Blocks 1-3) and GPU 1 (Blocks 4-5) in parallel; once both finish,
   if remaining wall-clock budget > 2.0h (of --max-hours), launches Block 6 AIME 2026 shards in parallel.
4. Compiles final hl2c_v22_t4_cal_master_results.json and hl2c_v22_t4_cal_report.md.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import torch


def _resolve_once(work_dir: Path, model_id: str, explicit_dir: Path | None) -> Path:
    kaggle_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(kaggle_dir))
    from worker_t4_cal import _resolve_model_dir
    return _resolve_model_dir(work_dir, model_id, explicit_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("./cal_results"))
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--max-hours", type=float, default=10.5)
    ap.add_argument("--n-gsm", type=int, default=100)
    ap.add_argument("--n-math", type=int, default=100)
    ap.add_argument("--n-musique", type=int, default=200)
    ap.add_argument("--ruler-n", type=int, default=25)
    ap.add_argument("--skip-aime", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"=== H-L2C v2.2 IEEE CAL Master Runner | PyTorch={torch.__version__} | CUDA GPUs={n_gpus} ===")
    for i in range(n_gpus):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name} | sm_{props.major}{props.minor} | {props.total_memory / (1024**2):.1f} MiB")

    model_dir = _resolve_once(args.work_dir, args.model_id, args.model_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    worker_py = str(Path(__file__).resolve().parent / "worker_t4_cal.py")
    report_py = str(Path(__file__).resolve().parent / "generate_cal_report.py")

    common_flags = [
        "--work-dir", str(args.work_dir),
        "--out-dir", str(args.out_dir),
        "--model-dir", str(model_dir),
        "--model-id", args.model_id,
        "--n-gsm", str(args.n_gsm),
        "--n-math", str(args.n_math),
        "--n-musique", str(args.n_musique),
        "--ruler-n", str(args.ruler_n),
    ]

    if n_gpus >= 2:
        env0 = os.environ.copy()
        env0["CUDA_VISIBLE_DEVICES"] = "0"
        env1 = os.environ.copy()
        env1["CUDA_VISIBLE_DEVICES"] = "1"

        p0 = subprocess.Popen([sys.executable, worker_py, "--role", "gpu0", *common_flags], env=env0)
        p1 = subprocess.Popen([sys.executable, worker_py, "--role", "gpu1", *common_flags], env=env1)
        rc0 = p0.wait()
        rc1 = p1.wait()
        if rc0 != 0 or rc1 != 0:
            print(f"[ERROR] Dual-GPU workers exited with rc0={rc0}, rc1={rc1}")
            # Still build partial report before failing
            subprocess.run([sys.executable, report_py, "--out-dir", str(args.out_dir)], check=False)
            return rc0 or rc1

        elapsed_hr = (time.perf_counter() - t_start) / 3600.0
        rem_hr = args.max_hours - elapsed_hr
        print(f"=== Blocks 1-5 finished in {elapsed_hr:.2f}h (remaining budget: {rem_hr:.2f}h) ===")
        if not args.skip_aime and rem_hr > 2.0:
            pa0 = subprocess.Popen(
                [sys.executable, worker_py, "--role", "aime_shard", "--shard-idx", "0", "--num-shards", "2", "--max-hours", f"{rem_hr:.2f}", *common_flags],
                env=env0,
            )
            pa1 = subprocess.Popen(
                [sys.executable, worker_py, "--role", "aime_shard", "--shard-idx", "1", "--num-shards", "2", "--max-hours", f"{rem_hr:.2f}", *common_flags],
                env=env1,
            )
            pa0.wait()
            pa1.wait()
    else:
        rc = subprocess.run([sys.executable, worker_py, "--role", "all", *common_flags]).returncode
        if rc != 0:
            subprocess.run([sys.executable, report_py, "--out-dir", str(args.out_dir)], check=False)
            return rc
        elapsed_hr = (time.perf_counter() - t_start) / 3600.0
        rem_hr = args.max_hours - elapsed_hr
        if not args.skip_aime and rem_hr > 2.5:
            subprocess.run(
                [sys.executable, worker_py, "--role", "aime_shard", "--shard-idx", "0", "--num-shards", "1", "--max-hours", f"{rem_hr:.2f}", *common_flags],
                check=False,
            )

    subprocess.run([sys.executable, report_py, "--out-dir", str(args.out_dir)], check=True)
    print(f"=== MASTER SUITE COMPLETE in {(time.perf_counter() - t_start)/60.0:.1f} min ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
