import json
import os
import statistics
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "raw" / "qwen"
OUT_DIR = ROOT / "intermediate"
REPORT_DIR = ROOT / "reports"
REQUESTS_OUT = OUT_DIR / "qwen_requests.parquet"
SESSIONS_OUT = OUT_DIR / "qwen_sessions.parquet"
BATCH_SIZE = 10000

request_schema = pa.schema([
    ("trace", pa.string()),
    ("request_uid", pa.string()),
    ("chat_id", pa.int64()),
    ("parent_request_uid", pa.string()),
    ("parent_chat_id", pa.int64()),
    ("session_uid", pa.string()),
    ("session_root_chat_id", pa.int64()),
    ("timestamp_s", pa.float64()),
    ("input_tokens", pa.int32()),
    ("output_tokens", pa.int32()),
    ("total_tokens", pa.int32()),
    ("workload_type", pa.string()),
    ("turn", pa.int32()),
    ("inter_turn_gap_s", pa.float64()),
    ("hash_block_count", pa.int32()),
    ("hash_ids", pa.list_(pa.int64())),
])

session_schema = pa.schema([
    ("trace", pa.string()),
    ("session_uid", pa.string()),
    ("session_root_chat_id", pa.int64()),
    ("workload_type", pa.string()),
    ("start_timestamp_s", pa.float64()),
    ("end_timestamp_s", pa.float64()),
    ("observed_span_s", pa.float64()),
    ("request_count", pa.int32()),
    ("max_turn", pa.int32()),
    ("total_input_tokens", pa.int64()),
    ("total_output_tokens", pa.int64()),
    ("total_tokens", pa.int64()),
    ("mean_inter_turn_gap_s", pa.float64()),
    ("median_inter_turn_gap_s", pa.float64()),
    ("max_inter_turn_gap_s", pa.float64()),
])

def trace_name(path):
    name = path.stem
    if name.startswith("qwen_"):
        name = name[5:]
    if name.endswith("_blksz_16"):
        name = name[:-9]
    return name

def write_batch(writer, batch):
    if batch:
        writer.write_table(pa.Table.from_pylist(batch, schema=request_schema))
        batch.clear()

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(RAW_DIR.glob("*.jsonl"))
    if not files:
        raise SystemExit("没有找到 raw/qwen/*.jsonl")

    if REQUESTS_OUT.exists() or SESSIONS_OUT.exists():
        raise SystemExit(
            "输出文件已经存在。为避免误覆盖，程序已停止。"
        )

    requests_tmp = Path(str(REQUESTS_OUT) + ".tmp")
    sessions_tmp = Path(str(SESSIONS_OUT) + ".tmp")
    requests_tmp.unlink(missing_ok=True)
    sessions_tmp.unlink(missing_ok=True)

    writer = pq.ParquetWriter(
        requests_tmp,
        request_schema,
        compression="zstd",
    )

    batch = []
    sessions = {}
    total_requests = 0
    trace_counts = {}

    try:
        for path in files:
            trace = trace_name(path)
            roots = {}
            timestamps = {}
            seen = set()
            trace_count = 0
            previous_timestamp = None

            print(f"正在处理 {path.name} ...", flush=True)

            with path.open("r", encoding="utf-8") as f:
                for line_number, line in enumerate(f, start=1):
                    row = json.loads(line)
                    chat_id = int(row["chat_id"])
                    parent_id = int(row["parent_chat_id"])
                    timestamp = float(row["timestamp"])

                    if chat_id in seen:
                        raise ValueError(
                            f"{path.name}:{line_number} chat_id 重复"
                        )
                    if previous_timestamp is not None and timestamp < previous_timestamp:
                        raise ValueError(
                            f"{path.name}:{line_number} 时间戳顺序错误"
                        )

                    if parent_id == -1:
                        root_id = chat_id
                        parent_uid = None
                        gap = None
                    else:
                        if parent_id not in roots:
                            raise ValueError(
                                f"{path.name}:{line_number} 找不到父请求 {parent_id}"
                            )
                        root_id = roots[parent_id]
                        parent_uid = f"{trace}:{parent_id}"
                        gap = timestamp - timestamps[parent_id]
                        if gap < 0:
                            raise ValueError(
                                f"{path.name}:{line_number} 轮次间隔为负数"
                            )

                    request_uid = f"{trace}:{chat_id}"
                    session_uid = f"{trace}:{root_id}"
                    input_tokens = int(row["input_length"])
                    output_tokens = int(row["output_length"])
                    workload_type = str(row["type"])
                    turn = int(row["turn"])
                    hashes = [int(x) for x in row["hash_ids"]]

                    batch.append({
                        "trace": trace,
                        "request_uid": request_uid,
                        "chat_id": chat_id,
                        "parent_request_uid": parent_uid,
                        "parent_chat_id": parent_id,
                        "session_uid": session_uid,
                        "session_root_chat_id": root_id,
                        "timestamp_s": timestamp,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": input_tokens + output_tokens,
                        "workload_type": workload_type,
                        "turn": turn,
                        "inter_turn_gap_s": gap,
                        "hash_block_count": len(hashes),
                        "hash_ids": hashes,
                    })

                    state = sessions.get(session_uid)
                    if state is None:
                        state = {
                            "trace": trace,
                            "session_uid": session_uid,
                            "session_root_chat_id": root_id,
                            "types": set(),
                            "start": timestamp,
                            "end": timestamp,
                            "count": 0,
                            "max_turn": 0,
                            "input": 0,
                            "output": 0,
                            "gaps": [],
                        }
                        sessions[session_uid] = state

                    state["types"].add(workload_type)
                    state["start"] = min(state["start"], timestamp)
                    state["end"] = max(state["end"], timestamp)
                    state["count"] += 1
                    state["max_turn"] = max(state["max_turn"], turn)
                    state["input"] += input_tokens
                    state["output"] += output_tokens
                    if gap is not None:
                        state["gaps"].append(gap)

                    roots[chat_id] = root_id
                    timestamps[chat_id] = timestamp
                    seen.add(chat_id)
                    previous_timestamp = timestamp
                    trace_count += 1
                    total_requests += 1

                    if len(batch) >= BATCH_SIZE:
                        write_batch(writer, batch)

                    if trace_count % 50000 == 0:
                        print(f"  已处理 {trace_count:,} 条", flush=True)

            trace_counts[trace] = trace_count
            print(f"  完成，共 {trace_count:,} 条", flush=True)

        write_batch(writer, batch)
        writer.close()
        writer = None

        session_rows = []
        for state in sessions.values():
            gaps = state["gaps"]
            session_rows.append({
                "trace": state["trace"],
                "session_uid": state["session_uid"],
                "session_root_chat_id": state["session_root_chat_id"],
                "workload_type": (
                    next(iter(state["types"]))
                    if len(state["types"]) == 1 else "mixed"
                ),
                "start_timestamp_s": state["start"],
                "end_timestamp_s": state["end"],
                "observed_span_s": state["end"] - state["start"],
                "request_count": state["count"],
                "max_turn": state["max_turn"],
                "total_input_tokens": state["input"],
                "total_output_tokens": state["output"],
                "total_tokens": state["input"] + state["output"],
                "mean_inter_turn_gap_s": statistics.mean(gaps) if gaps else None,
                "median_inter_turn_gap_s": statistics.median(gaps) if gaps else None,
                "max_inter_turn_gap_s": max(gaps) if gaps else None,
            })

        session_rows.sort(
            key=lambda x: (
                x["trace"],
                x["start_timestamp_s"],
                x["session_root_chat_id"],
            )
        )

        pq.write_table(
            pa.Table.from_pylist(session_rows, schema=session_schema),
            sessions_tmp,
            compression="zstd",
        )

        os.replace(requests_tmp, REQUESTS_OUT)
        os.replace(sessions_tmp, SESSIONS_OUT)

        summary = [
            f"requests={total_requests}",
            f"sessions={len(session_rows)}",
        ]
        for trace, count in trace_counts.items():
            summary.append(f"{trace}_requests={count}")

        report = REPORT_DIR / "qwen_conversion_summary.txt"
        report.write_text("\n".join(summary) + "\n", encoding="utf-8")

        print("\n转换完成")
        print(f"请求表：{REQUESTS_OUT}")
        print(f"会话表：{SESSIONS_OUT}")
        print(f"请求数：{total_requests:,}")
        print(f"会话数：{len(session_rows):,}")

    finally:
        if writer is not None:
            writer.close()

if __name__ == "__main__":
    main()
