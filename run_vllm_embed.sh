export LD_LIBRARY_PATH="/home/jason/anaconda3/envs/py310/lib/python3.10/site-packages/nvidia/cu13/lib:/home/jason/anaconda3/envs/py310/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib:/home/jason/anaconda3/envs/py310/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH"
/home/jason/anaconda3/envs/py310/bin/vllm serve BAAI/bge-m3 \
  --port 8003 \
  --gpu-memory-utilization 0.12 \
  --max-model-len 4096 \
  --compilation-config '{"cudagraph_mode": "none"}' \
  --trust-remote-code \
  --host 0.0.0.0