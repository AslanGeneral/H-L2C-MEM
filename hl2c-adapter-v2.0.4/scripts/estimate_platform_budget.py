"""Compute exact Qualia platform GPU training budget vs. $4.00 available credits."""

import asyncio

try:
    import qualia
except ImportError:
    qualia = None

BUDGET_USD = 4.00
# Spec Table 8: 100M-150M total tokens (Stage A 30-50M + Stage B 70-100M); 1x A100 takes ~5-8h for 150M train alone
# => A100 throughput = 150M / 8h = 18.75 M tok/h (conservative) to 150M / 5h = 30.0 M tok/h (optimistic)
A100_MTOK_PER_HR_LOW = 150.0 / 8.0   # 18.75 M tok/h
A100_MTOK_PER_HR_HIGH = 150.0 / 5.0  # 30.00 M tok/h

# L4 (24 GB, sm_89, 121 TFLOPS BF16 vs A100 312 TFLOPS BF16 = 0.388x compute; ~0.32x-0.40x effective 2B train throughput)
L4_MTOK_PER_HR_LOW = A100_MTOK_PER_HR_LOW * 0.32    # 6.0 M tok/h
L4_MTOK_PER_HR_HIGH = A100_MTOK_PER_HR_HIGH * 0.40  # 12.0 M tok/h

OFFERS = [
    ("a100x1-4c32g (on_demand)", "A100 80GB", 2.84, A100_MTOK_PER_HR_LOW, A100_MTOK_PER_HR_HIGH, "No preemption; needs fla#1598 check"),
    ("a100x1-12c170g (reserved)", "A100 80GB", 2.87, A100_MTOK_PER_HR_LOW, A100_MTOK_PER_HR_HIGH, "Dedicated pool; 170 GB host RAM for N=10^6"),
    ("l4x1-8c32g (spot)", "L4 24GB", 0.70, L4_MTOK_PER_HR_LOW, L4_MTOK_PER_HR_HIGH, "Preemptible (checkpoint every 15m); sm_89 BF16+FA2"),
    ("l4x1-8c32g (reserved)", "L4 24GB", 0.94, L4_MTOK_PER_HR_LOW, L4_MTOK_PER_HR_HIGH, "Never reclaimed; sm_89 BF16+FA2; ~18 GB VRAM headroom"),
    ("l4x1-8c32g (on_demand)", "L4 24GB", 1.16, L4_MTOK_PER_HR_LOW, L4_MTOK_PER_HR_HIGH, "Immediate start; sm_89 BF16+FA2"),
]


async def main() -> None:
    rows = []
    for offer, gpu, rate, tph_lo, tph_hi, notes in OFFERS:
        hrs_for_4 = BUDGET_USD / rate
        mtok_lo_4 = hrs_for_4 * tph_lo
        mtok_hi_4 = hrs_for_4 * tph_hi
        cost_100m_lo = (100.0 / tph_hi) * rate
        cost_100m_hi = (100.0 / tph_lo) * rate
        cost_150m_lo = (150.0 / tph_hi) * rate
        cost_150m_hi = (150.0 / tph_lo) * rate
        # Full suite adds ~30% time for Gates B/C/D + ablations
        rows.append({
            "offer": offer,
            "gpu": gpu,
            "usd_per_hr": round(rate, 2),
            "hours_for_4usd": round(hrs_for_4, 2),
            "mtok_in_4usd_low": round(mtok_lo_4, 1),
            "mtok_in_4usd_high": round(mtok_hi_4, 1),
            "usd_for_100m_low": round(cost_100m_lo, 2),
            "usd_for_100m_high": round(cost_100m_hi, 2),
            "usd_for_150m_low": round(cost_150m_lo, 2),
            "usd_for_150m_high": round(cost_150m_hi, 2),
            "fits_full_150m_in_4usd": False,
            "notes": notes,
        })
        print(
            f"{offer:28s} | ${rate:.2f}/hr | $4 -> {hrs_for_4:.2f}h ({mtok_lo_4:.1f}-{mtok_hi_4:.1f}M tok) "
            f"| 100M: ${cost_100m_lo:.2f}-${cost_100m_hi:.2f} | 150M: ${cost_150m_lo:.2f}-${cost_150m_hi:.2f}"
        )

    if qualia is None:
        print("(Skipping Qualia table recording outside Qualia runtime.)")
        return
    try:
        tbl = qualia.table(
            "hl2c-v204-platform-budget",
            title="Platform GPU training hours and token budgets vs. $4.00 credits",
            replace_own=True,
        )
        receipt = await tbl.write(rows, row_ids=[f"offer-{i}" for i in range(len(rows))])
        print("Recorded table:", receipt)
    except Exception:
        print("(Skipping Qualia table recording outside Qualia runtime.)")


if __name__ == "__main__":
    asyncio.run(main())
