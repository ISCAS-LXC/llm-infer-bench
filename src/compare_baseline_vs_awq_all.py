import json
import math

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


def print_stats(name, stats):
    print(f"=== {name} ===")
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")
    print()


def print_delta(name_a, stats_a, name_b, stats_b):
    print(f"=== delta ({name_a} - {name_b}) ===")
    for key in [
        "avg_latency_seconds",
        "p50_latency_seconds",
        "p95_latency_seconds",
        "overall_tokens_per_second",
    ]:
        delta = stats_a[key] - stats_b[key]
        print(f"{key}: {delta:+.4f}")
    print()


def main():
    all_stats = {name: load_stats(path) for name, path in FILES.items()}

    order = [
        "baseline_seq", "awq_seq",
        "baseline_c2", "awq_c2",
        "baseline_c4", "awq_c4",
    ]
    for name in order:
        print_stats(name, all_stats[name])

    print_delta("awq_seq", all_stats["awq_seq"], "baseline_seq", all_stats["baseline_seq"])
    print_delta("awq_c2", all_stats["awq_c2"], "baseline_c2", all_stats["baseline_c2"])
    print_delta("awq_c4", all_stats["awq_c4"], "baseline_c4", all_stats["baseline_c4"])


if __name__ == "__main__":
    main()