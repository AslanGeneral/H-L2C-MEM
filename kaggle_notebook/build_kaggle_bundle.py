"""Build the verified, bug-fixed Kaggle CLI dataset zip & T4 x2 runner notebook."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile


WS_ROOT = Path(__file__).resolve().parents[1]
PORT_DIR = WS_ROOT / "kaggle_cli_port"
DATASET_ZIP = PORT_DIR / "dataset" / "hl2c-v2.2-t4-cal-kaggle.zip"
RUNNER_IPYNB = PORT_DIR / "kernel" / "hl2c_v22_t4x2_cal_runner.ipynb"


def build_notebook() -> None:
    cells = [
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import subprocess, torch\n",
                "print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPUs:', torch.cuda.device_count())\n",
                "for i in range(torch.cuda.device_count()):\n",
                "    p = torch.cuda.get_device_properties(i)\n",
                "    print(f'GPU {i}: {p.name} | sm_{p.major}{p.minor} | {p.total_memory / (1024**2):.1f} MiB')\n",
                "print(subprocess.check_output(['df', '-h', '/kaggle/working'], text=True))\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!pip -q install \"transformers>=5.0.0\" safetensors tqdm huggingface_hub datasets accelerate\n",
                "import os, transformers, datasets, safetensors\n",
                "print('transformers:', transformers.__version__, 'datasets:', datasets.__version__, 'safetensors:', safetensors.__version__)\n",
                "# Optional HF token from Kaggle Secrets (prevents rate-limit during Qwen/Qwen3.5-2B & AIME download)\n",
                "try:\n",
                "    from kaggle_secrets import UserSecretsClient\n",
                "    for secret_key in ('HF-Token', 'HF_TOKEN'):\n",
                "        try:\n",
                "            tok = UserSecretsClient().get_secret(secret_key)\n",
                "            if tok:\n",
                "                os.environ['HF_TOKEN'] = tok\n",
                "                print(f'Loaded Hugging Face secret: {secret_key}')\n",
                "                break\n",
                "        except Exception:\n",
                "            pass\n",
                "except Exception:\n",
                "    print('No Kaggle secret configured; proceeding with anonymous Hugging Face download.')\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import pathlib, shutil, zipfile\n",
                "\n",
                "work = pathlib.Path('/kaggle/working/hl2c')\n",
                "if work.exists():\n",
                "    shutil.rmtree(work)\n",
                "work.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "inp_base = pathlib.Path('/kaggle/input')\n",
                "print('Top-level /kaggle/input entries:', list(inp_base.iterdir()))\n",
                "\n",
                "# FIXED: Recursively locate either an auto-unzipped 'hl2c-v2.2' directory (including\n",
                "# /kaggle/input/datasets/<user>/<slug>/hl2c-v2.2) OR a bundled *.zip archive.\n",
                "v22_dirs = sorted(p for p in inp_base.rglob('hl2c-v2.2') if p.is_dir() and (p / 'kaggle' / 'run_t4x2_cal_master.py').exists())\n",
                "zip_cands = sorted(inp_base.rglob('*.zip'))\n",
                "\n",
                "if v22_dirs:\n",
                "    src_root = v22_dirs[0].parent\n",
                "    print('Found auto-unzipped dataset root:', src_root)\n",
                "    for sub in ('hl2c-v2.2', 'hl2c-adapter-v2.0.4'):\n",
                "        if (src_root / sub).exists():\n",
                "            shutil.copytree(src_root / sub, work / sub, dirs_exist_ok=True)\n",
                "elif zip_cands:\n",
                "    print('Extracting zip archive:', zip_cands[0])\n",
                "    with zipfile.ZipFile(zip_cands[0]) as zf:\n",
                "        zf.extractall(work)\n",
                "else:\n",
                "    raise FileNotFoundError(f'Neither hl2c-v2.2 directory nor *.zip found under {inp_base}')\n",
                "\n",
                "required_paths = [\n",
                "    work / 'hl2c-v2.2' / 'kaggle' / 'run_t4x2_cal_master.py',\n",
                "    work / 'hl2c-v2.2' / 'kaggle' / 'worker_t4_cal.py',\n",
                "    work / 'hl2c-adapter-v2.0.4' / 'artifacts' / 'production_release' / 'adapter_v204_fp16.pt',\n",
                "    work / 'hl2c-adapter-v2.0.4' / 'artifacts' / 'production_corpus' / 'corpus_index.npz',\n",
                "]\n",
                "for rp in required_paths:\n",
                "    assert rp.exists(), f'Missing required file after unpack: {rp}'\n",
                "print('Verified work contents:', [p.name for p in sorted(work.iterdir())])\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!python3 /kaggle/working/hl2c/hl2c-v2.2/tests/run_all_tests.py\n",
                "!python3 /kaggle/working/hl2c/hl2c-v2.2/examples/attach_adapter_to_qwen35.py --tiny-cpu\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Full H-L2C v2.2 Dual-GPU T4 x2 IEEE CAL Suite (~10.5h cap)\n",
                "!python3 /kaggle/working/hl2c/hl2c-v2.2/kaggle/run_t4x2_cal_master.py \\\n",
                "    --work-dir /kaggle/working/hl2c \\\n",
                "    --out-dir /kaggle/working/cal_results \\\n",
                "    --max-hours 10.5\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Optional (~35-45 min on T4 x2): External SOTA Baselines (SnapKV, H2O, Quest, ArkVale)\n",
                "# Uncomment to run parallel across GPU 0 (systems + RULER) and GPU 1 (MuSiQue n=100):\n",
                "# !CUDA_VISIBLE_DEVICES=0 python3 /kaggle/working/hl2c/hl2c-v2.2/kaggle/run_sota_baselines_t4.py --work-dir /kaggle/working/hl2c --out-dir /kaggle/working/sota_baselines_t4 --tasks systems,ruler &\n",
                "# !CUDA_VISIBLE_DEVICES=1 python3 /kaggle/working/hl2c/hl2c-v2.2/kaggle/run_sota_baselines_t4.py --work-dir /kaggle/working/hl2c --out-dir /kaggle/working/sota_baselines_t4 --tasks musique &\n",
                "# !wait\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import pathlib, shutil\n",
                "res_dir = pathlib.Path('/kaggle/working/cal_results')\n",
                "for f in sorted(res_dir.glob('*')):\n",
                "    if f.is_file():\n",
                "        shutil.copy2(f, pathlib.Path('/kaggle/working') / f.name)\n",
                "rep = res_dir / 'hl2c_v22_t4_cal_report.md'\n",
                "if rep.exists():\n",
                "    print(rep.read_text(encoding='utf-8'))\n",
            ],
        },
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    RUNNER_IPYNB.parent.mkdir(parents=True, exist_ok=True)
    RUNNER_IPYNB.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote fixed Kaggle runner notebook: {RUNNER_IPYNB}")


def build_dataset_zip() -> None:
    include_files = [
        # Required production artifacts & held-out evaluation datasets from hl2c-adapter-v2.0.4
        "hl2c-adapter-v2.0.4/artifacts/production_corpus/corpus_index.npz",
        "hl2c-adapter-v2.0.4/artifacts/production_release/adapter_v204_fp16.pt",
        "hl2c-adapter-v2.0.4/data/eval_gsm8k_test.json",
        "hl2c-adapter-v2.0.4/data/eval_math500.json",
        "hl2c-adapter-v2.0.4/data/eval_musique_dev.json",
        "hl2c-adapter-v2.0.4/data/external_corpus_knowledge.jsonl",
        "hl2c-adapter-v2.0.4/data/val_wikitext2_test.jsonl",
        "hl2c-adapter-v2.0.4/scripts/build_external_corpus_index.py",
        "hl2c-adapter-v2.0.4/scripts/evaluate_full_suite.py",
        "hl2c-adapter-v2.0.4/scripts/evaluate_v21_lossless.py",
        "hl2c-adapter-v2.0.4/scripts/export_and_serve.py",
    ]
    # Add all .py source files in hl2c-adapter-v2.0.4/hl2c_adapter and hl2c-v2.2/{hl2c_v22,kaggle,tests}
    for rel_dir in (
        "hl2c-adapter-v2.0.4/hl2c_adapter",
        "hl2c-v2.2/hl2c_v22",
        "hl2c-v2.2/kaggle",
        "hl2c-v2.2/tests",
        "hl2c-v2.2/examples",
    ):
        for p in sorted((WS_ROOT / rel_dir).rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            include_files.append(str(p.relative_to(WS_ROOT)))

    DATASET_ZIP.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    with zipfile.ZipFile(DATASET_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in sorted(set(include_files)):
            full = WS_ROOT / rel
            assert full.exists(), f"Missing file for dataset zip: {full}"
            zf.write(full, arcname=rel)
            added += 1
    size_mb = DATASET_ZIP.stat().st_size / (1024 * 1024)
    print(f"Built clean Kaggle dataset zip: {DATASET_ZIP} ({added} files, {size_mb:.2f} MiB)")


if __name__ == "__main__":
    build_notebook()
    build_dataset_zip()
