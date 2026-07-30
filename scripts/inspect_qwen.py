import json
import math
from collections import Counter
from pathlib import Path

DATA = Path.home() / "agent-moe-data/raw/qwen"

def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    idx = round((len(values) - 1) * p)
    return values[idx]

def summary(values):
    return {
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p99": percentile(values, 0.99),
        "max": max(values) if values else None,
    }

for path in sorted(DATA.glob("*.jsonl")):
    rows = []
    schemas = Counter()
    invalid = 0
    monotonic_errors = 0
    previous_ts = float("-inf")

    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            try:
                row = json.loads(line)
            except Exception:
                invalid += 1
                continue

            schemas[tuple(sorted(row))] += 1

            ts = float(row["timestamp"])
            if ts < previous_ts:
                monotonic_errors += 1
            previous_ts = ts

            rows.append(row)

    by_id = {row["chat_id"]: row for row in rows}
    missing_parents = 0
    negative_gaps = 0
    inter_turn_gaps = []

    for row in rows:
        parent_id = row["parent_chat_id"]
        if parent_id == -1:
            continue

        parent = by_id.get(parent_id)
        if parent is None:
            missing_parents += 1
            continue

        gap = float(row["timestamp"]) - float(parent["timestamp"])
        if gap < 0:
            negative_gaps += 1
        else:
            inter_turn_gaps.append(gap)

    input_lengths = [int(r["input_length"]) for r in rows]
    output_lengths = [int(r["output_length"]) for r in rows]
    turns = [int(r["turn"]) for r in rows]
    timestamps = [float(r["timestamp"]) for r in rows]
    types = Counter(r["type"] for r in rows)

    hash_mismatch = sum(
        len(r["hash_ids"]) != math.ceil(int(r["input_length"]) / 16)
        for r in rows
    )

    one_second = Counter(int(t) for t in timestamps)
    duration = max(timestamps) - min(timestamps) if timestamps else 0
    qps_values = list(one_second.values())

    result = {
        "file": path.name,
        "rows": len(rows),
        "invalid_json": invalid,
        "schema_variants": len(schemas),
        "types": dict(types),
        "duration_seconds": duration,
        "average_qps": len(rows) / duration if duration > 0 else None,
        "one_second_qps": summary(qps_values),
        "input_tokens": summary(input_lengths),
        "output_tokens": summary(output_lengths),
        "turn": summary(turns),
        "first_turn_requests": sum(r["parent_chat_id"] == -1 for r in rows),
        "multi_turn_requests": sum(r["parent_chat_id"] != -1 for r in rows),
        "inter_turn_gap_seconds": summary(inter_turn_gaps),
        "missing_parents": missing_parents,
        "negative_gaps": negative_gaps,
        "timestamp_order_errors": monotonic_errors,
        "hash_block_count_mismatch": hash_mismatch,
    }

    print("\n" + "=" * 80)
    print(json.dumps(result, ensure_ascii=False, indent=2))
