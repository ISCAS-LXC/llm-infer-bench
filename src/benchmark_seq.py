import json
import os
import time
import requests

HOST = "http://127.0.0.1:8000"
MODEL = "qwen2.5-7b-instruct"
OUTPUT = "/home/dongfeng/llm-infer-bench/results/benchmark_seq.jsonl"

PROMPTS = [
    "Write one sentence about NVIDIA A100.",
    "Write one sentence about vLLM.",
    "What is the capital of Japan?",
    "Explain GPU in one sentence.",
    "What is quantization in large language model inference?",
]

MAX_TOKENS = 128
TEMPERATURE = 0.0
NUM_ROUNDS = 3


def run_one(prompt: str):
    url = f"{HOST}/v1/completions"
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
    }

    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=120)
    t1 = time.perf_counter()
    resp.raise_for_status()

    data = resp.json()
    latency = t1 - t0

    return {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "latency_seconds": latency,
        "usage": data["usage"],
        "text": data["choices"][0]["text"],
    }


def main():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

    total = NUM_ROUNDS * len(PROMPTS)
    done = 0

    with open(OUTPUT, "w", encoding="utf-8") as f:
        for round_id in range(1, NUM_ROUNDS + 1):
            for prompt in PROMPTS:
                done += 1
                record = run_one(prompt)
                record["round_id"] = round_id
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(
                    f"[{done}/{total}] round={round_id} "
                    f"latency={record['latency_seconds']:.4f}s prompt={prompt}"
                )


if __name__ == "__main__":
    main()