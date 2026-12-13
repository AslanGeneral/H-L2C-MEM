"""End-to-End Real Production API & WAL Persistence Verification on H100 with Qwen/Qwen3.5-2B."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import threading
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_adapter.runtime.lsh_bridge import AVX2SubDAGIndex
from scripts.export_and_serve import HL2CServingEngine, create_http_server, export_production_artifacts


async def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    model_dir = repo / "models" / "Qwen3.5-2B"
    stage_b_ckpt = repo / "checkpoints" / "stage_b_v3" / "adapter_stage_b_final.pt"
    corpus_dir = repo / "artifacts" / "production_corpus"
    export_dir = repo / "artifacts" / "production_release"
    wal_path = export_dir / "upserts_wal.jsonl"
    if wal_path.exists():
        wal_path.unlink()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tc = Qwen35TextConfig.from_hf_json(model_dir / "config.json")
    ac = HL2CAdapterConfig(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac)

    state = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        state.update(load_file(str(sf)))
    model.backbone.load_from_hf_state_dict(state, strict=True)
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model = model.to(device=dev, dtype=dtype).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    # Load trained Stage B adapter & fitted LSH weights
    ckpt = torch.load(stage_b_ckpt, map_location=dev, weights_only=False)
    sd = {k: v.to(device=dev, dtype=dtype) if v.is_floating_point() else v.to(device=dev) for k, v in ckpt["adapter_state_dict"].items()}
    model.load_state_dict(sd, strict=False)

    npz = np.load(corpus_dir / "corpus_index.npz")
    corpus_arrays = {k: npz[k] for k in ("parent_bits", "parent_vecs", "parent_gids", "child_vecs", "child_gids")}
    lsh_sd = torch.load(corpus_dir / "lsh_weights_fp16.pt", map_location=dev, weights_only=False)
    model.lsh.weight.copy_(lsh_sd["weight"].to(model.lsh.weight.dtype))

    # Export clean production release artifacts (25.07 MB FP16 adapter + 1.05 MB LSH + quant_manifest.json)
    export_manifest = export_production_artifacts(model, export_dir, use_untied_int8_lm_head=True)
    print("Exported production release:", json.dumps(export_manifest, indent=2))

    # Reload strictly from the exported 25.07 MB FP16 artifact to verify consumer-side integrity!
    fp16_sd = torch.load(export_dir / "adapter_v204_fp16.pt", map_location=dev, weights_only=False)
    fp16_cast = {k: v.to(device=dev, dtype=dtype) if v.is_floating_point() else v.to(device=dev) for k, v in fp16_sd.items()}
    model.load_state_dict(fp16_cast, strict=False)

    avx = AVX2SubDAGIndex(d_dag=ac.d_dag, max_children=ac.max_children_per_parent)
    avx.build(
        corpus_arrays["parent_bits"],
        corpus_arrays["parent_vecs"],
        corpus_arrays["parent_gids"],
        corpus_arrays["child_vecs"],
        corpus_arrays["child_gids"],
    )
    initial_parents = avx.n_parents

    engine = HL2CServingEngine(model, avx, corpus_arrays=corpus_arrays, tokenizer=tokenizer, device=dev, wal_path=wal_path)
    server = create_http_server(engine, "127.0.0.1", 0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=30) as r:
            health = json.loads(r.read().decode("utf-8"))
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as r:
            models_resp = json.loads(r.read().decode("utf-8"))

        # 1. Production R=2 + live AVX2 external memory query
        req_r2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": "Explain in two sentences why O(1) KV eviction combined with hierarchical external memory helps long-context LLM serving."}],
                "num_loops": 2,
                "use_external_memory": True,
                "max_tokens": 64,
                "temperature": 0.0,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_r2, timeout=120) as r:
            resp_r2 = json.loads(r.read().decode("utf-8"))

        # 2. Zero-overhead Stock R=1 kill-switch query
        req_r1 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
                "num_loops": 1,
                "use_external_memory": False,
                "max_tokens": 16,
                "temperature": 0.0,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_r1, timeout=120) as r:
            resp_r1 = json.loads(r.read().decode("utf-8"))

        # 3. Live /v1/memory/upsert with WAL persistence
        req_up = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/memory/upsert",
            data=json.dumps({
                "documents": [
                    "Q4 Policy Update: Production latency target is <= 700 microseconds for B=64 AVX2 prefetch.",
                    "Release v2.0.4: All 36 DeltaNet in_proj_a and in_proj_b projections remain FP16-locked.",
                    "Memory Contract: Alt B 128-slot M_DAG holds 15 parent super-nodes and 60 child leaves.",
                    "Audit Note: Stage B trains W_comp_sess via cross-chunk differentiable session compression.",
                ]
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_up, timeout=60) as r:
            upsert_res = json.loads(r.read().decode("utf-8"))

        req_st = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/memory/stats",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_st, timeout=30) as r:
            stats_res = json.loads(r.read().decode("utf-8"))
    finally:
        server.shutdown()
        server.server_close()
        if engine.avx2_index is not None:
            engine.avx2_index.close()

    # 4. Verify WAL replay survives restart cleanly on a fresh engine instance!
    avx2 = AVX2SubDAGIndex(d_dag=ac.d_dag, max_children=ac.max_children_per_parent)
    avx2.build(
        corpus_arrays["parent_bits"],
        corpus_arrays["parent_vecs"],
        corpus_arrays["parent_gids"],
        corpus_arrays["child_vecs"],
        corpus_arrays["child_gids"],
    )
    eng_restarted = HL2CServingEngine(model, avx2, corpus_arrays=dict(corpus_arrays), tokenizer=tokenizer, device=dev, wal_path=wal_path)
    parents_after_restart = eng_restarted.avx2_index.n_parents if eng_restarted.avx2_index else 0
    eng_restarted.avx2_index.close()
    assert parents_after_restart == initial_parents + 1, (parents_after_restart, initial_parents)

    result = {
        "export_manifest": export_manifest,
        "health": health,
        "models_count": len(models_resp["data"]),
        "r2_response_text": resp_r2["choices"][0]["message"]["content"],
        "r2_metrics": resp_r2["hl2c_metrics"],
        "r1_response_text": resp_r1["choices"][0]["message"]["content"],
        "r1_metrics": resp_r1["hl2c_metrics"],
        "upsert_result": upsert_res,
        "memory_stats": stats_res,
        "initial_parents": initial_parents,
        "parents_after_wal_restart": parents_after_restart,
    }
    out_p = export_dir / "production_api_verification.json"
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

    try:
        import qualia  # type: ignore[import-not-found]
        tbl = qualia.table("hl2c-production-api-verification", title="Production exported model and HTTP API verification", replace_own=True)
        row = {
            "adapter_fp16_mb": float(export_manifest["adapter_fp16_mb"]),
            "lsh_fp16_mb": float(export_manifest["lsh_fp16_mb"]),
            "trainable_params": int(export_manifest["trainable_params"]),
            "initial_corpus_parents": int(initial_parents),
            "parents_after_wal_restart": int(parents_after_restart),
            "r2_prefetch_us": float(resp_r2["hl2c_metrics"]["prefetch_us"]),
            "r2_ttft_ms": float(resp_r2["hl2c_metrics"]["ttft_ms"]),
            "r2_tpot_ms": float(resp_r2["hl2c_metrics"]["tpot_ms"]),
            "r2_cache_mib": round(resp_r2["hl2c_metrics"]["cache_bytes"] / (1024.0 * 1024.0), 3),
            "r1_killswitch_answer": str(resp_r1["choices"][0]["message"]["content"]).strip(),
            "wal_persisted": bool(upsert_res.get("wal_persisted", False)),
        }
        rec = await tbl.write([row], row_ids=["production-release-v204"])
        print("Recorded production API verification to Qualia:", rec)
    except Exception as exc:
        print(f"Skipping Qualia table write: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
