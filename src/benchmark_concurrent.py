import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

HOST = "http://127.0.0.1:8000"
MODEL = "qwen2.5-7b-instruct"

PROMPTS = [
    "Write one sentence about NVIDIA A100.",
    "Write one sentence about vLLM.",
    "What is the capital of Japan?",
    "Explain GPU in one sentence.",
]

TEMPERATURE = 0.0


def run_one(host: str, model: str, prompt: str, max_tokens: int, temperature: float,
            concurrency: int, round_id: int):
    url = f"{host}/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=120)
    t1 = time.perf_counter()
    resp.raise_for_status()

    data = resp.json()
    return {
        "round_id": round_id,
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "concurrency": concurrency,
        "latency_seconds": t1 - t0,
        "usage": data["usage"],
        "text": data["choices"][0]["text"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--num-rounds", type=int, default=3)
    parser.add_argument(
        "--output",
        default=None,
        help="optional output path; if omitted, auto-generate by concurrency",
    )
    args = parser.parse_args()

    output = args.output
    if output is None:
        output = (
            f"/home/dongfeng/llm-infer-bench/results/"
            f"benchmark_concurrent_c{args.concurrency}.jsonl"
        )

    os.makedirs(os.path.dirname(output), exist_ok=True)

    all_records = []
    total = args.num_rounds * len(PROMPTS)
    done = 0

    for round_id in range(1, args.num_rounds + 1):
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = [
                executor.submit(
                    run_one,
                    args.host,
                    args.model,
                    prompt,
                    args.max_tokens,
                    args.temperature,
                    args.concurrency,
                    round_id,
                )
                for prompt in PROMPTS
            ]
            for future in as_completed(futures):
                done += 1
                record = future.result()
                all_records.append(record)
                print(
                    f"[{done}/{total}] round={record['round_id']} "
                    f"concurrency={record['concurrency']} "
                    f"latency={record['latency_seconds']:.4f}s "
                    f"prompt={record['prompt']}"
                )

    with open(output, "w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"saved to: {output}")


if __name__ == "__main__":
    main()