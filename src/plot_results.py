import json
import math
import os

import matplotlib.pyplot as plt

FILES = {
    "baseline_seq": "/home/dongfeng/llm-infer-bench/results/benchmark_seq.jsonl",
    "baseline_c2": "/home/dongfeng/llm-infer-bench/results/benchmark_concurrent_c2.jsonl",
    "baseline_c4": "/home/dongfeng/llm-infer-bench/results/benchmark_concurrent_c4.jsonl",
    "awq_seq": "/home/dongfeng/llm-infer-bench/results/benchmark_seq_awq.jsonl",
    "awq_c2": "/home/dongfeng/llm-infer-bench/results/benchmark_concurrent_awq_c2.jsonl",
    "awq_c4": "/home/dongfeng/llm-infer-bench/results/benchmark_concurrent_awq_c4.jsonl",
}


def percentile(sorted_values, p):
    if not sorted_values:
        raise ValueError("empty input")
    k = math.ceil(len(sorted_values) * p) - 1
    k = max(0, min(k, len(sorted_values) - 1))
    return sorted_values[k]


def load_stats(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    latencies = [x["latency_seconds"] for x in records]
    completion_tokens = [x["usage"]["completion_tokens"] for x in records]

    latencies_sorted = sorted(latencies)
    total_latency = sum(latencies)
    total_completion_tokens = sum(completion_tokens)

    return {
        "num_requests": len(records),
        "avg_latency_seconds": total_latency / len(latencies),
        "p50_latency_seconds": percentile(latencies_sorted, 0.50),
        "p95_latency_seconds": percentile(latencies_sorted, 0.95),
        "overall_tokens_per_second": total_completion_tokens / total_latency,
    }


def main():
    out_dir = "/home/dongfeng/llm-infer-bench/results/figures"
    os.makedirs(out_dir, exist_ok=True)

    baseline = [
        load_stats(FILES["baseline_seq"]),
        load_stats(FILES["baseline_c2"]),
        load_stats(FILES["baseline_c4"]),
    ]
    awq = [
        load_stats(FILES["awq_seq"]),
        load_stats(FILES["awq_c2"]),
        load_stats(FILES["awq_c4"]),
    ]

    x_labels = ["seq", "c2", "c4"]
    x = [0, 1, 2]

    # 图1：avg latency
    plt.figure(figsize=(8, 5))
    plt.plot(x, [s["avg_latency_seconds"] for s in baseline], marker="o", label="baseline")
    plt.plot(x, [s["avg_latency_seconds"] for s in awq], marker="o", label="awq")
    plt.xticks(x, x_labels)
    plt.xlabel("setting")
    plt.ylabel("avg latency (s)")
    plt.title("Baseline vs AWQ: Average Latency")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/avg_latency.png", dpi=200)
    plt.close()

    # 图2：tokens/s
    plt.figure(figsize=(8, 5))
    plt.plot(x, [s["overall_tokens_per_second"] for s in baseline], marker="o", label="baseline")
    plt.plot(x, [s["overall_tokens_per_second"] for s in awq], marker="o", label="awq")
    plt.xticks(x, x_labels)
    plt.xlabel("setting")
    plt.ylabel("tokens / second")
    plt.title("Baseline vs AWQ: Throughput")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/tokens_per_second.png", dpi=200)
    plt.close()

    # 图3：p95 latency
    plt.figure(figsize=(8, 5))
    plt.plot(x, [s["p95_latency_seconds"] for s in baseline], marker="o", label="baseline")
    plt.plot(x, [s["p95_latency_seconds"] for s in awq], marker="o", label="awq")
    plt.xticks(x, x_labels)
    plt.xlabel("setting")
    plt.ylabel("p95 latency (s)")
    plt.title("Baseline vs AWQ: P95 Latency")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/p95_latency.png", dpi=200)
    plt.close()

    print(f"saved figures to: {out_dir}")


if __name__ == "__main__":
    main()