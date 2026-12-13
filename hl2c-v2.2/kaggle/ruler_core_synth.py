"""Self-Contained RULER-Core Synthetic & Multi-Doc Long-Context Benchmark Generator & Scorer.

Implements the 4 canonical RULER task families across controlled context lengths (4K, 8K, 16K, 32K):
  1. NIAH_MK     : Multi-Key Needle-in-a-Haystack (7-digit magic number retrieval across depths)
  2. VT          : Multi-Hop Variable Tracking (4-hop assignment chain recall)
  3. CWE         : Common Words Extraction (top-5 most frequent target words recall)
  4. QA_MultiDoc : Real MuSiQue supporting paragraphs embedded at 15%-85% depth in long distractors
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


_FILLER_SENTENCES = [
    "The grass is green, the sky is blue, and the afternoon wind drifts gently across the quiet valley.",
    "Archive records indicate that seasonal rainfall varied steadily across coastal monitoring stations.",
    "During routine inspection, engineers verified every calibrated gauge along the eastern corridor.",
    "Historical manuscripts often preserve marginal notes added decades after the original binding.",
    "Ocean currents transport thermal energy between equatorial basins and higher-latitude shelves.",
    "botanical surveys cataloged moss species thriving along shaded granite ledges above the timberline.",
    "Railway schedules shifted seasonally to accommodate grain shipments from inland agricultural hubs.",
    "Acoustic measurements inside timber concert halls depend heavily on humidity and wall geometry.",
]

_WORD_BANK = [
    "albatross", "apricot", "archipelago", "armadillo", "astrolabe", "avalanche", "balustrade", "barometer",
    "basalt", "bergamot", "bison", "bluejay", "boulder", "bramble", "bungalow", "cactus",
    "caldera", "camellia", "canyon", "caravel", "cardamom", "caribou", "carnation", "cathedral",
    "cedar", "centrifuge", "chameleon", "chariot", "chestnut", "chrysanthemum", "cinnamon", "citadel",
    "clarinet", "cliffside", "cobblestone", "colibri", "compass", "copper", "coriander", "cormorant",
    "courtyard", "cranberry", "crescent", "crocodile", "crocus", "crystal", "cypress", "daffodil",
    "dandelion", "delta", "dolphin", "dragonfly", "driftwood", "dromedary", "eclipse", "edelweiss",
    "emerald", "estuary", "eucalyptus", "falcon", "fern", "fjord", "flamingo", "flint",
    "fountain", "foxglove", "fresco", "galley", "gardenia", "garnet", "gazelle", "geyser",
    "glacier", "gondola", "granite", "grapefruit", "grebe", "grotto", "halcyon", "harbor",
    "harpsichord", "hawthorn", "hazelnut", "hedgehog", "heliotrope", "hemlock", "heron", "hibiscus",
    "hornbill", "hummingbird", "hyacinth", "ibis", "icicle", "iguana", "indigo", "iris",
    "island", "ivory", "jacaranda", "jackal", "jade", "jaguar", "jasmine", "juniper",
    "kestrel", "kingfisher", "kiwi", "lagoon", "lantern", "larch", "larkspur", "lavender",
    "lemming", "leopard", "lichen", "lighthouse", "lilac", "limestone", "linden", "llama",
    "lobelia", "lobster", "lotus", "lute", "lynx", "macaw", "magnolia", "magpie",
    "mahogany", "malachite", "manatee", "mandolin", "mangrove", "maple", "marigold", "marmot",
    "meadow", "meerkat", "meteor", "mimosa", "minnow", "mistral", "monarch", "monsoon",
    "moonstone", "moorland", "mosaic", "mulberry", "mushroom", "mustang", "myrtle", "narwhal",
    "nautilus", "nectarine", "nightingale", "nutmeg", "oasis", "obsidian", "ocelot", "octopus",
    "oleander", "olive", "onyx", "opal", "orangutan", "orchid", "oriole", "osprey",
    "otter", "owl", "pagoda", "palisade", "palmetto", "panther", "papaya", "papyrus",
    "parchment", "partridge", "pavilion", "pebble", "pelican", "pendulum", "peony", "peregrine",
    "peridot", "persimmon", "petrel", "pheasant", "phoenix", "piazza", "pinecone", "pistachio",
    "plateau", "platypus", "plover", "plumage", "pomegranate", "poplar", "porcelain", "porcupine",
    "prairie", "primrose", "ptarmigan", "puffin", "puma", "pumpkin", "quartz", "quetzal",
    "quince", "quiver", "radish", "rainforest", "raven", "redwood", "reef", "reindeer",
    "rhododendron", "ridge", "riverbank", "rosemary", "rowan", "ruby", "saffron", "sagebrush",
    "salamander", "sandstone", "sapphire", "sardine", "savanna", "scallop", "scarab", "schooner",
    "scorpion", "seabird", "seahorse", "sequoia", "serenade", "serval", "shamrock", "shellfish",
    "shoreline", "silverfish", "skylark", "slate", "snowdrop", "solstice", "sparrow", "spinel",
    "spruce", "starfish", "starling", "steppe", "stork", "strawberry", "sturgeon", "sunflower",
    "sunstone", "swallow", "sycamore", "tamarind", "tangerine", "tapir", "tarragon", "terrace",
    "thistle", "thrush", "thunder", "thyme", "tiger", "timber", "topaz", "tornado",
    "tortoise", "toucan", "trellis", "trillium", "trout", "tulip", "tundra", "turmeric",
    "turquoise", "turtle", "umbrella", "urchin", "valerian", "valley", "vanilla", "verbena",
    "vermilion", "viburnum", "violet", "vireo", "volcano", "vulture", "wallaby", "walnut",
    "walrus", "warbler", "waterfall", "waterlily", "weasel", "wharf", "whippet", "whirlpool",
    "wildflower", "willow", "wisteria", "wolverine", "wombat", "woodpecker", "wren", "yarrow",
    "yew", "zebra", "zephyr", "zinnia",
]


def _count_tokens(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def _trim_to_token_budget(
    tokenizer: Any,
    build_fn: Callable[[int], str],
    target_tokens: int,
    initial_units: int,
    min_units: int = 1,
) -> Tuple[str, int]:
    """Adjust filler unit count with <= 4 encodes so prompt length lands in [target-220, target-32]."""
    lo_target = max(64, target_tokens - 220)
    hi_target = max(lo_target + 32, target_tokens - 32)
    units = max(min_units, initial_units)

    for _ in range(5):
        txt = build_fn(units)
        n_tok = _count_tokens(tokenizer, txt)
        if lo_target <= n_tok <= hi_target:
            return txt, n_tok
        if n_tok <= 0:
            break
        ratio = (target_tokens - 96) / float(n_tok)
        new_units = max(min_units, int(round(units * ratio)))
        if new_units == units:
            new_units = units + (1 if n_tok < lo_target else -1)
        units = max(min_units, new_units)
    txt = build_fn(units)
    return txt, _count_tokens(tokenizer, txt)


def _make_niah_mk(
    rng: random.Random,
    tokenizer: Any,
    target_len: int,
    sample_idx: int,
    filler_unit_toks: int,
) -> Dict[str, Any]:
    n_keys = 6
    keys = [f"{rng.choice(['amber','bravo','cobalt','delta','ember','frost','gamma','helix'])}-{rng.randint(1000,9999)}" for _ in range(n_keys)]
    # Ensure distinct keys
    while len(set(keys)) < n_keys:
        keys = [f"key-{sample_idx}-{k}-{rng.randint(1000,9999)}" for k in range(n_keys)]
    vals = [str(rng.randint(1000000, 9999999)) for _ in range(n_keys)]
    target_idx = rng.randrange(n_keys)
    target_key, target_val = keys[target_idx], vals[target_idx]
    needles = [f"One of the special magic numbers for {k} is: {v}." for k, v in zip(keys, vals)]

    header = "A special magic number is hidden within the following text. Read carefully and memorize it.\n\n"
    footer = f"\n\nQuestion: What is the special magic number for {target_key}? Reply with ONLY the 7-digit number."
    base_toks = _count_tokens(tokenizer, header + "\n".join(needles) + footer)
    est_units = max(8, (target_len - base_toks - 96) // max(1, filler_unit_toks))

    def _build(n_units: int) -> str:
        lines = [_FILLER_SENTENCES[(sample_idx + i) % len(_FILLER_SENTENCES)] for i in range(n_units)]
        # Place needles uniformly across 10%..88% depth
        for j, ndl in enumerate(needles):
            pos = max(1, min(len(lines) - 1, int(len(lines) * (0.10 + 0.78 * (j / max(1, n_keys - 1))))))
            lines.insert(pos, ndl)
        return header + "\n".join(lines) + footer

    prompt_txt, n_tok = _trim_to_token_budget(tokenizer, _build, target_len, est_units, min_units=8)
    return {
        "id": f"niah_mk_{target_len}_{sample_idx}",
        "task": "NIAH_MK",
        "context_len": target_len,
        "actual_tokens": n_tok,
        "prompt": prompt_txt,
        "gold": target_val,
        "meta": {"target_key": target_key, "n_needles": n_keys},
    }


def _gen_var_name(rng: random.Random, used: set) -> str:
    letters = "abcdefghijklmnopqrstuvwxyz"
    while True:
        v = rng.choice(letters) + str(rng.randint(1, 9)) + rng.choice(letters) + rng.choice(letters)
        if v not in used:
            used.add(v)
            return v


def _make_vt(
    rng: random.Random,
    tokenizer: Any,
    target_len: int,
    sample_idx: int,
    filler_unit_toks: int,
) -> Dict[str, Any]:
    used_vars = set()
    n_chains = 4
    chain_len = 4
    chains: List[Tuple[str, List[str], List[str]]] = []
    used_vals = set()
    for _ in range(n_chains):
        while True:
            val = str(rng.randint(10000, 99999))
            if val not in used_vals:
                used_vals.add(val)
                break
        vnames = [_gen_var_name(rng, used_vars) for _ in range(chain_len)]
        stmts = [f"VAR {vnames[0]} = {val}"]
        for j in range(1, chain_len):
            stmts.append(f"VAR {vnames[j]} = {vnames[j - 1]}")
        chains.append((val, vnames, stmts))

    t_val, t_vars, _ = chains[0]
    all_stmts = [s for _, _, stmts in chains for s in stmts]
    rng.shuffle(all_stmts)
    # Keep topological order inside each chain while interleaving chains across depths
    ordered_stmts: List[str] = []
    for hop in range(chain_len):
        hop_stmts = [chains[c][2][hop] for c in range(n_chains)]
        rng.shuffle(hop_stmts)
        ordered_stmts.extend(hop_stmts)

    header = (
        "Memorize and track the chains of variable assignments hidden in the text below.\n"
        "Example: If VAR a = 105 and VAR b = a, then both a and b have value 105.\n\n"
    )
    footer = (
        f"\n\nQuestion: Find all variables in the text above that are assigned the value {t_val} "
        "(directly or via another variable). Reply with ONLY the comma-separated variable names."
    )
    base_toks = _count_tokens(tokenizer, header + "\n".join(ordered_stmts) + footer)
    est_units = max(12, (target_len - base_toks - 96) // max(1, filler_unit_toks))

    def _build(n_units: int) -> str:
        lines = [_FILLER_SENTENCES[(sample_idx * 3 + i) % len(_FILLER_SENTENCES)] for i in range(n_units)]
        m = len(ordered_stmts)
        for j, stmt in enumerate(ordered_stmts):
            pos = max(1, min(len(lines) - 1, int(len(lines) * (0.08 + 0.82 * (j / max(1, m - 1))))))
            lines.insert(pos, stmt)
        return header + "\n".join(lines) + footer

    prompt_txt, n_tok = _trim_to_token_budget(tokenizer, _build, target_len, est_units, min_units=12)
    return {
        "id": f"vt_{target_len}_{sample_idx}",
        "task": "VT",
        "context_len": target_len,
        "actual_tokens": n_tok,
        "prompt": prompt_txt,
        "gold": t_vars,
        "meta": {"target_val": t_val},
    }


def _make_cwe(
    rng: random.Random,
    tokenizer: Any,
    target_len: int,
    sample_idx: int,
) -> Dict[str, Any]:
    words_pool = list(_WORD_BANK)
    rng.shuffle(words_pool)
    targets = words_pool[:5]
    distractors = words_pool[5:]

    header = (
        "Below is a numbered list of words. Some target words appear many times while most appear only 1 or 2 times.\n"
        "Identify the 5 most frequently occurring words.\n\n"
    )
    footer = "\n\nQuestion: What are the 5 most common words in the list above? Reply with ONLY the 5 words separated by commas."
    # Estimate ~5 tokens per "1234. word "
    est_items = max(60, (target_len - 140) // 5)

    def _build(n_items: int) -> str:
        bag: List[str] = []
        # Repeat each target word 18 times (or min 8 times if tiny test)
        rep_t = max(8, min(22, n_items // 20))
        for tw in targets:
            bag.extend([tw] * rep_t)
        rem = max(10, n_items - len(bag))
        # Use distractors (at most 2 times each, plus synthetic numbered noise words if needed)
        idx_d = 0
        while len(bag) < n_items:
            if idx_d < len(distractors) * 2:
                w = distractors[idx_d % len(distractors)]
            else:
                w = f"itemword{idx_d}"
            bag.append(w)
            idx_d += 1
        bag = bag[:n_items]
        local_rng = random.Random(sample_idx * 1009 + target_len + n_items)
        local_rng.shuffle(bag)
        body = " ".join(f"{i + 1}. {w}" for i, w in enumerate(bag))
        return header + body + footer

    prompt_txt, n_tok = _trim_to_token_budget(tokenizer, _build, target_len, est_items, min_units=60)
    return {
        "id": f"cwe_{target_len}_{sample_idx}",
        "task": "CWE",
        "context_len": target_len,
        "actual_tokens": n_tok,
        "prompt": prompt_txt,
        "gold": targets,
        "meta": {},
    }


def _make_qa_multidoc(
    rng: random.Random,
    tokenizer: Any,
    target_len: int,
    sample_idx: int,
    musique_recs: Sequence[Dict[str, Any]],
    start_offset: int,
) -> Dict[str, Any]:
    rec = musique_recs[(start_offset + sample_idx) % len(musique_recs)]
    raw_paras = rec.get("paragraphs", [])
    supp = [f"{p.get('title', '')}: {p.get('paragraph_text', '')}".strip() for p in raw_paras if p.get("is_supporting")]
    distractors = [f"{p.get('title', '')}: {p.get('paragraph_text', '')}".strip() for p in raw_paras if not p.get("is_supporting")]

    # Gather extra real distractor paragraphs from neighboring records so we can pad up to 32K
    cursor = (start_offset + sample_idx + 1) % len(musique_recs)
    while len(distractors) < 260:
        other = musique_recs[cursor]
        for p in other.get("paragraphs", []):
            if not p.get("is_supporting"):
                distractors.append(f"{p.get('title', '')}: {p.get('paragraph_text', '')}".strip())
        cursor = (cursor + 1) % len(musique_recs)

    header = (
        "Answer the question using ONLY the relevant passages below. "
        "Reply with ONLY the short exact entity name, date, or number.\n"
        "Example Question: Who directed the film Inception?\n"
        "Example Answer: Christopher Nolan\n\n"
    )
    footer = f"\n\nQuestion: {rec['question']}\nShort Answer:"
    avg_para_tok = max(60, _count_tokens(tokenizer, "\n\n".join(distractors[:10])) // 10)
    supp_tok = _count_tokens(tokenizer, "\n\n".join(supp))
    est_dist = max(4, (target_len - supp_tok - 180) // avg_para_tok)

    chosen_chunks: List[str] = []
    chosen_supp_idx: List[int] = []

    def _build(n_dist: int) -> str:
        nonlocal chosen_chunks, chosen_supp_idx
        d_slice = list(distractors[:n_dist])
        chunks = list(d_slice)
        s_indices: List[int] = []
        # Insert supporting paragraphs at 15%..82% depth (evicted out of 1K local tail at 4K+)
        for j, sp in enumerate(supp):
            pos = max(1, min(len(chunks), int(len(chunks) * (0.15 + 0.67 * (j / max(1, len(supp) - 1))))))
            chunks.insert(pos, sp)
        # Recompute exact supporting indices
        supp_set = set(supp)
        s_indices = [idx for idx, ch in enumerate(chunks) if ch in supp_set]
        chosen_chunks = chunks
        chosen_supp_idx = s_indices
        return header + "\n\n".join(chunks) + footer

    prompt_txt, n_tok = _trim_to_token_budget(tokenizer, _build, target_len, est_dist, min_units=4)
    golds = [rec["answer"]] + list(rec.get("answer_aliases", []) or [])
    return {
        "id": f"qa_{target_len}_{sample_idx}",
        "task": "QA_MultiDoc",
        "context_len": target_len,
        "actual_tokens": n_tok,
        "prompt": prompt_txt,
        "gold": golds,
        "question": rec["question"],
        "chunks": chosen_chunks,
        "supp_indices": chosen_supp_idx,
        "meta": {"source_id": rec.get("id", str(sample_idx))},
    }


def generate_ruler_core_suite(
    tokenizer: Any,
    musique_path: Path,
    lengths: Sequence[int] = (4096, 8192, 16384, 32768),
    n_per_task_len: int = 25,
    seed: int = 42,
    qa_start_offset: int = 300,
) -> List[Dict[str, Any]]:
    """Generate deterministic RULER-Core suite across (NIAH_MK, VT, CWE, QA_MultiDoc)."""
    rng = random.Random(seed)
    musique_recs = json.loads(Path(musique_path).read_text(encoding="utf-8"))
    filler_unit_toks = max(8, _count_tokens(tokenizer, _FILLER_SENTENCES[0] + "\n"))

    samples: List[Dict[str, Any]] = []
    for L in lengths:
        for i in range(n_per_task_len):
            samples.append(_make_niah_mk(rng, tokenizer, int(L), i, filler_unit_toks))
            samples.append(_make_vt(rng, tokenizer, int(L), i, filler_unit_toks))
            samples.append(_make_cwe(rng, tokenizer, int(L), i))
            samples.append(_make_qa_multidoc(rng, tokenizer, int(L), i, musique_recs, qa_start_offset))
    return samples


def score_ruler_prediction(
    task: str,
    pred: str,
    gold: Any,
    qa_em_f1_fn: Optional[Callable[[str, List[str]], Tuple[float, float]]] = None,
) -> Dict[str, float]:
    """Score a single RULER-Core prediction cleanly."""
    clean = (pred or "").strip()
    if task == "NIAH_MK":
        g_str = str(gold).strip()
        hit = 1.0 if g_str in clean else 0.0
        return {"score": hit, "em": hit, "f1": hit}

    if task == "VT":
        gold_vars = {v.lower() for v in gold}
        pred_vars = {m.lower() for m in re.findall(r"\b[a-z][0-9][a-z]{2}\b", clean.lower())}
        if not pred_vars:
            pred_vars = {t.strip(",.;: ").lower() for t in re.split(r"[\s,;]+", clean) if t.strip(",.;: ")}
        tp = len(gold_vars & pred_vars)
        recall = tp / max(1, len(gold_vars))
        prec = tp / max(1, len(pred_vars))
        f1 = (2 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0
        em = 1.0 if gold_vars.issubset(pred_vars) and len(pred_vars) == len(gold_vars) else 0.0
        return {"score": recall, "em": em, "f1": f1}

    if task == "CWE":
        gold_words = {w.lower() for w in gold}
        pred_tokens = {t.lower() for t in re.findall(r"[a-zA-Z0-9]+", clean)}
        tp = len(gold_words & pred_tokens)
        recall = tp / max(1, len(gold_words))
        prec = tp / max(1, min(len(pred_tokens), 10)) if pred_tokens else 0.0
        f1 = (2 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0
        em = 1.0 if tp == len(gold_words) else 0.0
        return {"score": recall, "em": em, "f1": f1}

    if task == "QA_MultiDoc":
        golds = list(gold) if isinstance(gold, (list, tuple)) else [str(gold)]
        if qa_em_f1_fn is not None:
            em, f1 = qa_em_f1_fn(clean, golds)
        else:
            em = 1.0 if any(g.lower() in clean.lower() for g in golds if g) else 0.0
            f1 = em
        return {"score": em, "em": em, "f1": f1}

    raise ValueError(f"Unknown RULER task: {task}")
