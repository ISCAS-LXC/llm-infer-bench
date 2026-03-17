#!/usr/bin/env bash
set -e

source /home/dongfeng/miniconda3/etc/profile.d/conda.sh
conda activate llm-infer-bench
source /home/dongfeng/llm-infer-bench/scripts/env.sh

AWQ_MODEL_DIR=/home/dongfeng/llm-infer-bench/models/Qwen2.5-7B-Instruct-AWQ

python -m vllm.entrypoints.openai.api_server \
  --model "$AWQ_MODEL_DIR" \
  --served-model-name qwen2.5-7b-instruct-awq \
  --host 0.0.0.0 \
  --port 8001 \
  --dtype half \
  --quantization awq_marlin \
  --gpu-memory-utilization 0.90 \
  --max-model-len 4096