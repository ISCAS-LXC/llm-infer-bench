#!/usr/bin/env bash

export PROJECT_ROOT=/home/dongfeng/llm-infer-bench
export MODEL_DIR=$PROJECT_ROOT/models/Qwen2.5-7B-Instruct

export LD_LIBRARY_PATH=/home/dongfeng/miniconda3/envs/llm-infer-bench/lib/python3.10/site-packages/nvidia/nvjitlink/lib:/home/dongfeng/miniconda3/envs/llm-infer-bench/lib/python3.10/site-packages/nvidia/cusparse/lib:/usr/local/cuda-12.8/targets/x86_64-linux/lib
