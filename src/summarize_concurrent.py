import argparse
import json
import math


def percentile(sorted_values, p):
    if not sorted_values:
        raise ValueError("empty input")
    k = math.ceil(len(sorted_values) * p) - 1
    k = max(0, min(k, len(sorted_values) - 1))
    return sorted_values[k]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        required=True,
        help="path to benchmark_concurrent jsonl file",
    )
    args = parser.parse_args()

    records = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    latencies = [x["latency_seconds"] for x in records]
    completion_tokens = [x["usage"]["completion_tokens"] for x in records]

    latencies_sorted = sorted(latencies)
    total_latency = sum(latencies)
    total_completion_tokens = sum(completion_tokens)

    print(f"input_file: {args.input}")
    print(f"num_requests: {len(records)}")
    print(f"avg_latency_seconds: {total_latency / len(latencies):.4f}")
    print(f"min_latency_seconds: {min(latencies):.4f}")
    print(f"p50_latency_seconds: {percentile(latencies_sorted, 0.50):.4f}")
    print(f"p95_latency_seconds: {percentile(latencies_sorted, 0.95):.4f}")
    print(f"max_latency_seconds: {max(latencies):.4f}")
    print(f"avg_completion_tokens: {total_completion_tokens / len(completion_tokens):.2f}")
    print(f"total_completion_tokens: {total_completion_tokens}")
    print(f"overall_tokens_per_second: {total_completion_tokens / total_latency:.2f}")


if __name__ == "__main__":
    main()