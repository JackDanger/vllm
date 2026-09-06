#!/bin/bash
cd /workspace
export PYTHONPATH=/workspace:$PYTHONPATH
exec python -m vllm.entrypoints.openai.api_server \
  --model /models/Qwen3.8-Flash-Next-AWQ-INT4 \
  --served-model-name local \
  --tensor-parallel-size 4 \
  --dtype float16 \
  --max-model-len 16384 \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.965 \
  --trust-remote-code \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16]}' \
  --port 8080 --host 0.0.0.0
