#!/usr/bin/env bash
set -e

source /home/dongfeng/miniconda3/etc/profile.d/conda.sh
conda activate llm-infer-bench
source /home/dongfeng/llm-infer-bench/scripts/env.sh

mkdir -p /home/dongfeng/llm-infer-bench/results/nsys

nsys profile \
  -o /home/dongfeng/llm-infer-bench/results/nsys/baseline_server_c2 \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" \
    --served-model-name qwen2.5-7b-instruct \
    --host 0.0.0.0 \
    --port 8000 \
    --dtype auto \
    --gpu-memory-utilization 0.90 \
    --max-model-len 4096
