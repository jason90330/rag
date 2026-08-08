# docker run --gpus all \
#   --privileged --ipc=host -p 8001:8001 \
#   -v ~/.cache/huggingface:/root/.cache/huggingface \
#   vllm/vllm-openai:unlimited-ocr baidu/Unlimited-OCR \
#   --trust-remote-code \
#   --logits_processors vllm.model_executor.models.unlimited_ocr:NGramPerReqLogitsProcessor \
#   --no-enable-prefix-caching \
#   --mm-processor-cache-gb 0 \
#   --tensor-parallel-size 1

#!/bin/bash
# Launch Surya OCR 2 (datalab-to/surya-ocr-2) via vLLM OpenAI-compatible server on port 8002

PYTHON_ENV="/home/jason/anaconda3/envs/py310/bin/python"

# Export CUDA library paths to locate libnvrtc.so.13 and NVIDIA dependencies
export LD_LIBRARY_PATH="/home/jason/anaconda3/envs/py310/lib/python3.10/site-packages/nvidia/cu13/lib:/home/jason/anaconda3/envs/py310/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib:/home/jason/anaconda3/envs/py310/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH"

echo "Starting vLLM server with Surya OCR 2 (datalab-to/surya-ocr-2) on port 8002..."
$PYTHON_ENV -m vllm.entrypoints.openai.api_server \
  --model datalab-to/surya-ocr-2 \
  --trust-remote-code \
  --port 8002 \
  --dtype bfloat
  --kv-cache-dtype fp8 \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --max-num-seqs 1 \
  --gpu-memory-utilization 0. \
  --compilation-config '{"cudagraph_mode": "none"}' \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --host 0.0.0.0