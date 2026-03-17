import json
import math

SEQ_INPUT = "/home/dongfeng/llm-infer-bench/results/benchmark_seq.jsonl"
CONC_INPUT = "/home/dongfeng/llm-infer-bench/results/benchmark_concurrent.jsonl"


def percentile(sorted_values, p):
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
    seq_stats = load_stats(SEQ_INPUT)
    conc_stats = load_stats(CONC_INPUT)

    print("=== sequential ===")
    for k, v in seq_stats.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    print("\n=== concurrent ===")
    for k, v in conc_stats.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    print("\n=== delta (concurrent - sequential) ===")
    for key in [
        "avg_latency_seconds",
        "p50_latency_seconds",
        "p95_latency_seconds",
        "overall_tokens_per_second",
    ]:
        delta = conc_stats[key] - seq_stats[key]
        print(f"{key}: {delta:+.4f}")


if __name__ == "__main__":
    main()