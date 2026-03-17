#!/usr/bin/env bash
set -e

source /home/dongfeng/miniconda3/etc/profile.d/conda.sh
conda activate llm-infer-bench
source /home/dongfeng/llm-infer-bench/scripts/env.sh

python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_DIR" \
  --served-model-name qwen2.5-7b-instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto \
  --gpu-memory-utilization 0.90 \
  --max-model-len 4096
