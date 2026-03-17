import argparse
import json
import os
import time
import requests

PROMPTS = [
    "Write one sentence about NVIDIA A100.",
    "Write one sentence about vLLM.",
    "What is the capital of Japan?",
    "Explain GPU in one sentence.",
    "What is quantization in large language model inference?",
]

TEMPERATURE = 0.0


def run_one(host: str, model: str, prompt: str, max_tokens: int, temperature: float):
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
    latency = t1 - t0

    return {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "latency_seconds": latency,
        "usage": data["usage"],
        "text": data["choices"][0]["text"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen2.5-7b-instruct")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-rounds", type=int, default=3)
    parser.add_argument(
        "--output",
        default="/home/dongfeng/llm-infer-bench/results/benchmark_seq.jsonl",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    total = args.num_rounds * len(PROMPTS)
    done = 0

    with open(args.output, "w", encoding="utf-8") as f:
        for round_id in range(1, args.num_rounds + 1):
            for prompt in PROMPTS:
                done += 1
                record = run_one(
                    args.host,
                    args.model,
                    prompt,
                    args.max_tokens,
                    args.temperature,
                )
                record["round_id"] = round_id
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(
                    f"[{done}/{total}] round={round_id} "
                    f"latency={record['latency_seconds']:.4f}s prompt={prompt}"
                )


if __name__ == "__main__":
    main()