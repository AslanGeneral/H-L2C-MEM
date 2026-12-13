"""Complete Step 4 (L4 2K-32K scaling & live v2.1 HTTP API) and persist all verified v2.1 tables."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import scripts.evaluate_v21_lossless as ev


def main() -> None:
    log_path = Path("../.bg-logs/bg-85a21286-c976-576d-9bd7-46fe49724f0d.log")
    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    ext_ret_rows = []
    ablation_rows = []
    wt2_ev_zero_drift = None
    for ln in lines:
        s = ln.strip()
        if s.startswith('{"method":'):
            ext_ret_rows.append(json.loads(s))
        elif s.startswith('{"variant":'):
            ablation_rows.append(json.loads(s))
        elif s.startswith("WT2 Evicted 1K (v2.1 zero-residual-drift):"):
            wt2_ev_zero_drift = json.loads(s.split("):", 1)[1].strip())

    assert len(ext_ret_rows) == 4, f"Expected 4 ext_ret_rows, got {len(ext_ret_rows)}"
    assert len(ablation_rows) == 10, f"Expected 10 ablation_rows, got {len(ablation_rows)}"
    assert wt2_ev_zero_drift is not None, "Missing wt2_ev_zero_drift"

    model, tokenizer, _ = ev.load_model_and_tokenizer(
        Path("models/Qwen3.5-2B"), adapter_ckpt=Path("checkpoints/stage_b_v3/adapter_stage_b_final.pt")
    )
    avx2_idx, arr, ext_store, _ = ev._load_external_corpus_and_store(
        Path("artifacts/production_corpus"), Path("data/external_corpus_knowledge.jsonl"), model, tokenizer
    )
    dev_recs = json.loads(Path("data/eval_musique_dev.json").read_text(encoding="utf-8"))

    print("=== Running Real L4 2K-32K O(1) Scaling ===")
    l4_scaling = ev.benchmark_long_context_scaling(
        model, context_lengths=(2048, 4096, 8192, 16384, 32768), decode_steps=20, avx2_index=avx2_idx,
    )
    print("=== Running Live v2.1 HTTP API & Upsert Recall Verification ===")
    api_v21 = ev.verify_v21_http_api(model, tokenizer, avx2_idx, arr, ext_store, dev_recs[4])
    print("Live v2.1 API test:", json.dumps(api_v21, indent=2))

    report = {
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "checkpoint": "checkpoints/stage_b_v3/adapter_stage_b_final.pt",
        "ext_retrieval_200": ext_ret_rows,
        "controlled_ablation": ablation_rows,
        "wt2_evicted_zero_drift": wt2_ev_zero_drift,
        "l4_scaling": l4_scaling,
        "live_api_v21": api_v21,
    }
    out_p = Path("artifacts/v21_lossless_report.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved complete v2.1 report to {out_p}")

    import qualia

    async def _record() -> None:
        r1 = await qualia.table("hl2c-v21-controlled-ablation").write(
            ablation_rows, row_ids=[r["variant"] for r in ablation_rows]
        )
        r2 = await qualia.table("hl2c-v21-ext-retrieval").write(
            ext_ret_rows, row_ids=[r["method"] for r in ext_ret_rows]
        )
        r3 = await qualia.table("hl2c-v21-l4-scaling").write(
            l4_scaling, row_ids=[f"{r['variant']}_{r['context_len']}" for r in l4_scaling]
        )
        r4 = await qualia.table("hl2c-v21-wt2-and-api").write(
            [{
                "hardware": report["hardware"],
                "checkpoint": report["checkpoint"],
                "wt2_evicted_zero_drift_ppl": float(wt2_ev_zero_drift["ppl"]),
                "wt2_post_evict_ppl": float(wt2_ev_zero_drift["post_evict_ppl"]),
                "musique_api_gold": str(api_v21["musique_sample_gold"]),
                "musique_api_answer": str(api_v21["musique_api_answer"]),
                "musique_api_routing_ms": float(api_v21["musique_api_metrics"]["routing_ms"]),
                "musique_api_tpot_ms": float(api_v21["musique_api_metrics"]["tpot_ms"]),
                "live_upsert_answer": str(api_v21["live_upsert_recall_answer"]),
                "live_upsert_parents": int(api_v21["upsert_res"]["total_parents"]),
            }],
            row_ids=["v21-zero-drift-and-api"],
        )
        print("Recorded Qualia v2.1 tables:", r1["claim_id"], r2["claim_id"], r3["claim_id"], r4["claim_id"])

    asyncio.run(_record())


if __name__ == "__main__":
    main()
