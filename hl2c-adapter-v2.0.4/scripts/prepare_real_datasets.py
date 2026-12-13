"""Download Qwen/Qwen3.5-2B weights and prepare leakage-filtered real training & evaluation datasets.

Outputs under <repo_root>/models/Qwen3.5-2B and <repo_root>/data/:
  - models/Qwen3.5-2B/                   : Frozen Qwen/Qwen3.5-2B weights, config, tokenizer
  - data/stage_a_reasoning.jsonl         : GSM8K train + MetaMathQA (filtered against GSM8K test & MATH-500)
  - data/stage_a_general.jsonl           : WikiText-103 train documents (20-30% general mix for Stage A)
  - data/val_wikitext2_test.jsonl        : Held-out WikiText-2 test split (Gate B PPL benchmark)
  - data/eval_gsm8k_test.json            : Held-out GSM8K test split (Gate B reasoning benchmark)
  - data/eval_math500.json               : Held-out MATH-500 test split (Gate B math benchmark)
  - data/stage_b_musique_train.json      : Answerable MuSiQue train strictly filtered against dev seeds
  - data/eval_musique_dev.json           : Held-out MuSiQue answerable validation split (Gate C benchmark)
  - data/external_corpus_knowledge.jsonl : 12,000+ real deduplicated paragraphs for production external index
  - data/dataset_manifest.json           : Exact counts and leakage audit statistics
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import random
import re
import sys
from typing import Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import load_dataset
from huggingface_hub import snapshot_download
from tqdm import tqdm

from hl2c_adapter.training.data import filter_musique_leakage

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "models" / "Qwen3.5-2B"
DATA_DIR = REPO_ROOT / "data"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def download_qwen35_2b() -> Dict[str, object]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Qwen/Qwen3.5-2B into {MODEL_DIR} ...")
    snapshot_download(
        repo_id="Qwen/Qwen3.5-2B",
        local_dir=str(MODEL_DIR),
        allow_patterns=[
            "config.json",
            "model.safetensors*",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "vocab.json",
            "merges.txt",
            "LICENSE",
        ],
    )
    sf_files = sorted(MODEL_DIR.glob("*.safetensors"))
    total_gb = sum(f.stat().st_size for f in sf_files) / 1e9
    print(f"Downloaded Qwen/Qwen3.5-2B: {len(sf_files)} safetensors file(s), {total_gb:.2f} GB")
    return {"model_dir": str(MODEL_DIR), "safetensors_files": len(sf_files), "size_gb": round(total_gb, 3)}


def prepare_datasets(seed: int = 42) -> Dict[str, object]:
    rng = random.Random(seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Held-out Gate B evaluation splits FIRST so we can enforce zero overlap with Stage A train
    print("Loading held-out eval benchmarks: GSM8K test, MATH-500, WikiText-2 test ...")
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    wt2_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")

    excluded_math_qs: Set[str] = set()
    gsm_eval_records = []
    for row in gsm_test:
        q = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        excluded_math_qs.add(_norm(q))
        gsm_eval_records.append({"question": q, "answer": a})
    (DATA_DIR / "eval_gsm8k_test.json").write_text(json.dumps(gsm_eval_records, indent=2), encoding="utf-8")

    math_eval_records = []
    for row in math500:
        p = str(row["problem"]).strip()
        excluded_math_qs.add(_norm(p))
        math_eval_records.append({
            "problem": p,
            "solution": str(row.get("solution", "")).strip(),
            "answer": str(row.get("answer", "")).strip(),
            "subject": str(row.get("subject", "")),
            "level": row.get("level", None),
        })
    (DATA_DIR / "eval_math500.json").write_text(json.dumps(math_eval_records, indent=2), encoding="utf-8")

    # Group WikiText-2 test lines into clean non-empty passages
    wt2_docs: List[str] = []
    cur_buf: List[str] = []
    for row in wt2_test:
        t = str(row["text"]).strip()
        if not t:
            continue
        cur_buf.append(t)
        if sum(len(x) for x in cur_buf) >= 2400:
            wt2_docs.append("\n".join(cur_buf))
            cur_buf = []
    if cur_buf:
        wt2_docs.append("\n".join(cur_buf))
    with open(DATA_DIR / "val_wikitext2_test.jsonl", "w", encoding="utf-8") as f:
        for d in wt2_docs:
            f.write(json.dumps({"text": d}) + "\n")

    # 2. Stage A Reasoning (75%): GSM8K train + leakage-filtered MetaMathQA subset
    print("Building Stage A reasoning dataset (GSM8K train + MetaMathQA) ...")
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    metamath = load_dataset("meta-math/MetaMathQA", split="train[:25000]")
    reasoning_rows: List[str] = []
    leaked_math = 0
    for row in tqdm(gsm_train, desc="GSM8K-train"):
        q = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        if _norm(q) in excluded_math_qs:
            leaked_math += 1
            continue
        reasoning_rows.append(f"Question: {q}\nSolution:\n{a}\n")

    for row in tqdm(metamath, desc="MetaMathQA"):
        q = str(row.get("query", "")).strip()
        orig_q = str(row.get("original_question", "")).strip()
        r = str(row.get("response", "")).strip()
        if not q or not r:
            continue
        if _norm(q) in excluded_math_qs or (orig_q and _norm(orig_q) in excluded_math_qs):
            leaked_math += 1
            continue
        reasoning_rows.append(f"Question: {q}\nSolution:\n{r}\n")

    rng.shuffle(reasoning_rows)
    with open(DATA_DIR / "stage_a_reasoning.jsonl", "w", encoding="utf-8") as f:
        for txt in reasoning_rows:
            f.write(json.dumps({"text": txt}) + "\n")

    # 3. Stage A General (25%): WikiText-103 train documents
    print("Building Stage A general language dataset (WikiText-103 train) ...")
    wt103 = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:250000]")
    gen_docs: List[str] = []
    cur_buf = []
    for row in tqdm(wt103, desc="WikiText-103"):
        t = str(row["text"]).strip()
        if not t:
            continue
        cur_buf.append(t)
        if sum(len(x) for x in cur_buf) >= 3500:
            gen_docs.append("\n".join(cur_buf))
            cur_buf = []
            if len(gen_docs) >= 12000:
                break
    if cur_buf and len(gen_docs) < 12000:
        gen_docs.append("\n".join(cur_buf))
    rng.shuffle(gen_docs)
    with open(DATA_DIR / "stage_a_general.jsonl", "w", encoding="utf-8") as f:
        for d in gen_docs:
            f.write(json.dumps({"text": d}) + "\n")

    # 4. Stage B Multi-Hop MuSiQue (answerable) with strict Open Item #2 leakage filter
    print("Loading & leakage-filtering MuSiQue (answerable) train and validation ...")
    msq_train = load_dataset("bdsaglam/musique", "answerable", split="train")
    msq_dev = load_dataset("bdsaglam/musique", "answerable", split="validation")

    dev_records = [dict(r) for r in tqdm(msq_dev, desc="MuSiQue-dev")]
    excluded_ids: Set[str] = set()
    excluded_qs: Set[str] = set()
    for rec in dev_records:
        if rec.get("id"):
            excluded_ids.add(str(rec["id"]))
        if rec.get("question"):
            excluded_qs.add(_norm(str(rec["question"])))
        for sub in rec.get("question_decomposition", []) or []:
            if isinstance(sub, dict):
                if sub.get("id"):
                    excluded_ids.add(str(sub["id"]))
                if sub.get("question"):
                    excluded_qs.add(_norm(str(sub["question"])))

    raw_train_records = [dict(r) for r in tqdm(msq_train, desc="MuSiQue-train")]
    clean_train_records, dropped_musique = filter_musique_leakage(raw_train_records, excluded_ids, excluded_qs)
    rng.shuffle(clean_train_records)

    (DATA_DIR / "stage_b_musique_train.json").write_text(json.dumps(clean_train_records), encoding="utf-8")
    (DATA_DIR / "eval_musique_dev.json").write_text(json.dumps(dev_records), encoding="utf-8")

    # 5. Production External Knowledge Corpus (12,000+ real deduplicated paragraphs from MuSiQue dev + train + WikiText)
    print("Building real external memory corpus (12,000 paragraphs) ...")
    seen_para: Set[str] = set()
    corpus_paras: List[Dict[str, str]] = []
    # Include all paragraphs from first 200 MuSiQue dev questions FIRST so live retrieval eval can test exact real recall
    for rec in dev_records[:250]:
        for p in rec.get("paragraphs", []):
            title = str(p.get("title", "")).strip()
            txt = str(p.get("paragraph_text", "")).strip()
            full_t = f"{title}: {txt}" if title else txt
            key = _norm(full_t)
            if len(full_t) >= 40 and key not in seen_para:
                seen_para.add(key)
                corpus_paras.append({"title": title, "text": full_t, "source": "musique_dev"})
    # Pad up to 12,000 unique paragraphs from MuSiQue train + WikiText-103 distractors
    for rec in clean_train_records:
        if len(corpus_paras) >= 12000:
            break
        for p in rec.get("paragraphs", []):
            if len(corpus_paras) >= 12000:
                break
            title = str(p.get("title", "")).strip()
            txt = str(p.get("paragraph_text", "")).strip()
            full_t = f"{title}: {txt}" if title else txt
            key = _norm(full_t)
            if len(full_t) >= 40 and key not in seen_para:
                seen_para.add(key)
                corpus_paras.append({"title": title, "text": full_t, "source": "musique_train"})

    # Make count a clean multiple of 4 (for 4 children per parent)
    n_usable = (len(corpus_paras) // 4) * 4
    corpus_paras = corpus_paras[:n_usable]
    with open(DATA_DIR / "external_corpus_knowledge.jsonl", "w", encoding="utf-8") as f:
        for item in corpus_paras:
            f.write(json.dumps(item) + "\n")

    manifest = {
        "stage_a_reasoning_records": len(reasoning_rows),
        "stage_a_math_leaked_dropped": leaked_math,
        "stage_a_general_docs": len(gen_docs),
        "val_wikitext2_docs": len(wt2_docs),
        "eval_gsm8k_test": len(gsm_eval_records),
        "eval_math500_test": len(math_eval_records),
        "stage_b_musique_raw_train": len(raw_train_records),
        "stage_b_musique_leaked_dropped": dropped_musique,
        "stage_b_musique_clean_train": len(clean_train_records),
        "eval_musique_dev": len(dev_records),
        "external_corpus_paragraphs": len(corpus_paras),
        "external_corpus_parents": len(corpus_paras) // 4,
    }
    (DATA_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


async def main() -> None:
    model_info = download_qwen35_2b()
    ds_info = prepare_datasets()
    summary = {"model": model_info, "datasets": ds_info}
    print(json.dumps(summary, indent=2))

    try:
        import qualia  # type: ignore[import-not-found]
        tbl = qualia.table("dataset-prep-manifest", title="Dataset and model preparation manifest", replace_own=True)
        row = {**ds_info, "model_size_gb": float(model_info["size_gb"])}
        receipt = await tbl.write([row], row_ids=["qwen35-2b-real-datasets"])
        print("Recorded dataset manifest to Qualia:", receipt)
    except Exception as exc:
        print(f"Skipping Qualia table write: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
