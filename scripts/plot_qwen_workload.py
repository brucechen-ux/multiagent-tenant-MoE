from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "reports"
FIG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

requests = pq.read_table(
    ROOT / "intermediate/qwen_requests.parquet",
    columns=[
        "trace", "timestamp_s", "input_tokens", "output_tokens",
        "workload_type", "inter_turn_gap_s"
    ],
).to_pandas()

sessions = pq.read_table(
    ROOT / "intermediate/qwen_sessions.parquet",
    columns=[
        "trace", "start_timestamp_s", "end_timestamp_s",
        "request_count", "workload_type", "total_tokens"
    ],
).to_pandas()

preferred = ["coder", "thinking", "traceA", "traceB"]
traces = [x for x in preferred if x in set(requests["trace"])]
colors = dict(zip(traces, ["C0", "C1", "C2", "C3"]))
requests["total_tokens"] = (
    requests["input_tokens"] + requests["output_tokens"]
)
requests["second"] = np.floor(requests["timestamp_s"]).astype(int)

if requests["second"].min() < 0:
    raise ValueError("发现负时间戳，停止画图")

duration = max(7200, int(requests["second"].max()) + 1)
seconds = np.arange(duration)
minutes = seconds / 60

def save(fig, filename):
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path = FIG_DIR / filename
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"已生成 {path}")

def ecdf(values):
    x = np.sort(np.asarray(values, dtype=float))
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y

# 1. QPS and arrival-token rate, including zero-request seconds.
fig, axes = plt.subplots(len(traces), 2, figsize=(14, 3 * len(traces)))
fig.suptitle("Request and Token Arrival Time Series")
for row, trace in enumerate(traces):
    part = requests[requests["trace"] == trace]
    qps = part.groupby("second").size().reindex(seconds, fill_value=0)
    token_rate = (
        part.groupby("second")["total_tokens"]
        .sum()
        .reindex(seconds, fill_value=0)
    )

    for col, values, ylabel in [
        (0, qps, "Requests/s"),
        (1, token_rate, "Arrival tokens/s"),
    ]:
        ax = axes[row, col]
        smooth = pd.Series(values).rolling(10, min_periods=1).mean()
        ax.plot(minutes, values, color=colors[trace], alpha=0.22, linewidth=0.5)
        ax.plot(minutes, smooth, color=colors[trace], linewidth=1.1)
        ax.set_ylabel(f"{trace}\n{ylabel}")
        ax.grid(alpha=0.25)
        if row == len(traces) - 1:
            ax.set_xlabel("Time (minutes)")
axes[0, 0].set_title("Raw per-second value + 10-second average")
axes[0, 1].set_title("Raw per-second value + 10-second average")
save(fig, "01_qps_token_rate.png")

# 2. Input/output token-length CDF.
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Input and Output Token Length CDF")
for ax, trace in zip(axes.flat, traces):
    part = requests[requests["trace"] == trace]
    for column, label, color in [
        ("input_tokens", "Input", "C0"),
        ("output_tokens", "Output", "C1"),
    ]:
        x, y = ecdf(part[column])
        ax.step(x, y, where="post", label=label, color=color)
    ax.set_title(trace)
    ax.set_xscale("log")
    ax.set_xlabel("Tokens (log scale)")
    ax.set_ylabel("Fraction of requests")
    ax.set_ylim(0, 1.01)
    ax.grid(alpha=0.25)
    ax.legend()
save(fig, "02_token_length_cdf.png")

# 3. Number of turns in each session.
fig, ax = plt.subplots(figsize=(9, 6))
fig.suptitle("Session Turn Count CDF")
for trace in traces:
    values = sessions.loc[sessions["trace"] == trace, "request_count"]
    x, y = ecdf(values)
    ax.step(x, y, where="post", label=trace, color=colors[trace])
ax.set_xscale("log", base=2)
ax.set_xlabel("Requests per session (log2 scale)")
ax.set_ylabel("Fraction of sessions")
ax.set_ylim(0, 1.01)
ax.grid(alpha=0.25)
ax.legend()
save(fig, "03_session_turn_cdf.png")

# 4. Time gap between adjacent turns.
fig, ax = plt.subplots(figsize=(9, 6))
fig.suptitle("Inter-Turn Gap CDF")
for trace in traces:
    values = requests.loc[
        (requests["trace"] == trace)
        & requests["inter_turn_gap_s"].notna(),
        "inter_turn_gap_s",
    ]
    if len(values) == 0:
        continue
    x, y = ecdf(values)
    ax.step(x, y, where="post", label=trace, color=colors[trace])
ax.set_xscale("symlog", linthresh=1)
ax.set_xlabel("Gap between turns (seconds, symlog scale)")
ax.set_ylabel("Fraction of inter-turn gaps")
ax.set_ylim(0, 1.01)
ax.grid(alpha=0.25)
ax.legend()
save(fig, "04_inter_turn_gap_cdf.png")

# 5. Observed active-session concurrency.
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Observed Active Session Concurrency")
for ax, trace in zip(axes.flat, traces):
    part = sessions[sessions["trace"] == trace]
    starts = np.floor(part["start_timestamp_s"]).astype(int).clip(0, duration - 1)
    ends = np.floor(part["end_timestamp_s"]).astype(int).clip(0, duration - 1)
    changes = np.zeros(duration + 1, dtype=np.int64)
    np.add.at(changes, starts, 1)
    np.add.at(changes, ends + 1, -1)
    concurrency = np.cumsum(changes[:-1])

    ax.plot(minutes, concurrency, color=colors[trace], linewidth=0.8)
    ax.set_title(trace)
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Active sessions")
    ax.grid(alpha=0.25)
save(fig, "05_session_concurrency.png")

# 6. Request share and token share by workload type.
composition = (
    requests.groupby("workload_type")
    .agg(requests=("workload_type", "size"), tokens=("total_tokens", "sum"))
    .sort_values("requests", ascending=True)
)
composition["request_share"] = composition["requests"] / composition["requests"].sum()
composition["token_share"] = composition["tokens"] / composition["tokens"].sum()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Workload Type Composition")
for ax, column, title in [
    (axes[0], "request_share", "Share of requests"),
    (axes[1], "token_share", "Share of tokens"),
]:
    bars = ax.barh(composition.index, composition[column], color="C0")
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in composition[column]], padding=3)
    ax.set_xlim(0, max(composition[column]) * 1.18)
    ax.set_xlabel("Share")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
save(fig, "06_workload_composition.png")

report_lines = [
    f"timeline_seconds={duration}",
    "qps_includes_zero_request_seconds=true",
    "arrival_tokens=input_tokens+output_tokens assigned to request arrival second",
    "session_concurrency=from first to last observed request; single-turn session counts for one second",
]
for trace in traces:
    trace_sessions = sessions[sessions["trace"] == trace]
    multi = (trace_sessions["request_count"] > 1).sum()
    report_lines.append(
        f"{trace}: requests={(requests['trace'] == trace).sum()}, "
        f"sessions={len(trace_sessions)}, "
        f"multi_turn_session_share={multi / len(trace_sessions):.4%}"
    )

(REPORT_DIR / "qwen_figure_definitions.txt").write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)

print("六类图全部生成完成")
