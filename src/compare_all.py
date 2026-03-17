import json
import math

FILES = {
    "seq": "/home/dongfeng/llm-infer-bench/results/benchmark_seq.jsonl",
    "c2": "/home/dongfeng/llm-infer-bench/results/benchmark_concurrent_c2.jsonl",
    "c4": "/home/dongfeng/llm-infer-bench/results/benchmark_concurrent_c4.jsonl",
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
    all_stats = {}
    for name, path in FILES.items():
        all_stats[name] = load_stats(path)

    for name in ["seq", "c2", "c4"]:
        print(f"=== {name} ===")
        stats = all_stats[name]
        for k, v in stats.items():
            if isinstance(v, float):
                print(f"{k}: {v:.4f}")
            else:
                print(f"{k}: {v}")
        print()

    base = all_stats["seq"]
    for name in ["c2", "c4"]:
        print(f"=== delta ({name} - seq) ===")
        stats = all_stats[name]
        for key in [
            "avg_latency_seconds",
            "p50_latency_seconds",
            "p95_latency_seconds",
            "overall_tokens_per_second",
        ]:
            delta = stats[key] - base[key]
            print(f"{key}: {delta:+.4f}")
        print()


if __name__ == "__main__":
    main()