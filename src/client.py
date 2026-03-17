import argparse
import json
import os
import time
import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen2.5-7b-instruct")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output", default="/home/dongfeng/llm-infer-bench/results/single_run.jsonl")
    args = parser.parse_args()

    url = f"{args.host}/v1/completions"
    payload = {
        "model": args.model,
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }

    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=120)
    t1 = time.perf_counter()

    resp.raise_for_status()
    data = resp.json()

    latency = t1 - t0
    record = {
        "model": args.model,
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "latency_seconds": latency,
        "usage": data["usage"],
        "text": data["choices"][0]["text"],
    }

    print("=== generated text ===")
    print(record["text"])
    print("=== usage ===")
    print(record["usage"])
    print("=== metrics ===")
    print(f"latency_seconds: {latency:.4f}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("=== saved to ===")
    print(args.output)


if __name__ == "__main__":
    main()