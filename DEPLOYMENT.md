# Deployment Guide

> **Serving the Deep Reasoning LLM in production, from a local Flask API to HuggingFace Hub hosting.**

## Local Inference Server

The simplest way to serve the model is through the built-in `scripts/inference.py` which supports interactive and batch modes.

### Interactive mode

```bash
python scripts/inference.py --config configs/base_config.yaml \
    --checkpoint checkpoints/step_25000.pt \
    --interactive
```

### Programmatic API

```python
from src.model.model import ReasoningLLMForCausalLM
from src.model.config import ReasoningLLMConfig
from src.tokenizer.tokenizer import ReasoningLLMTokenizer

# Load model
config = ReasoningLLMConfig.from_pretrained("checkpoints/step_25000")
model = ReasoningLLMForCausalLM.from_pretrained("checkpoints/step_25000")
tokenizer = ReasoningLLMTokenizer.from_pretrained("tokenizer/")

# Generate
prompt = "What is 15 + 27?"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(
    **inputs,
    max_new_tokens=256,
    temperature=0.7,
    top_k=40,
    top_p=0.9,
    do_sample=True
)
print(tokenizer.decode(outputs[0]))
```

### Flask REST API

For production serving, wrap the model in a Flask app:

| Endpoint | Method | Description | Request Body |
|----------|--------|-------------|-------------|
| `/v1/generate` | POST | Generate text | `{"prompt": "...", "max_tokens": 256, "temperature": 0.7}` |
| `/v1/health` | GET | Health check | None |
| `/v1/metrics` | GET | Model metadata | None |

Example request:

```bash
curl -X POST http://localhost:8000/v1/generate \
    -H "Content-Type: application/json" \
    -d '{"prompt": "Solve: 12 × 15 =", "max_tokens": 128, "temperature": 0.5}'
```

## HuggingFace Hub

The model is compatible with HuggingFace's `PreTrainedModel` and `PretrainedConfig`, making upload straightforward.

### Push to Hub

```bash
# Login first
huggingface-cli login

# Upload
python -c "
from src.model.model import ReasoningLLMForCausalLM
model = ReasoningLLMForCausalLM.from_pretrained('checkpoints/step_25000')
model.push_to_hub('ana01011/deep-reasoning-llm-110m')
"
```

### Load from Hub (anywhere)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "ana01011/deep-reasoning-llm-110m",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained("ana01011/deep-reasoning-llm-110m")
```

> **Note:** `trust_remote_code=True` is required because the model uses a custom architecture not in the core Transformers library.

## Quantization

Reduce memory footprint for deployment on smaller hardware:

| Mode | Model Size | Speed (tok/s) | Quality vs FP16 | Requirements |
|------|-----------|---------------|-----------------|-------------|
| FP16 | 220 MB | 1.0× (baseline) | — | Any GPU |
| INT8 (bitsandbytes) | 110 MB | 1.1× | ~99% | `pip install bitsandbytes` |
| INT4 (GPTQ) | 65 MB | 1.2× | ~97% | `pip install auto-gptq` |
| INT4 (AWQ) | 60 MB | 1.3× | ~98% | `pip install awq` |

```python
# INT8 quantization at load time
model = ReasoningLLMForCausalLM.from_pretrained(
    "checkpoints/step_25000",
    load_in_8bit=True,
    device_map="auto"
)
```

## Containerization

### Docker

```dockerfile
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# Copy project
COPY . .

# Install Python deps
RUN pip install --no-cache-dir -r requirements.txt

# Expose API port
EXPOSE 8000

# Start server
CMD ["python", "-m", "uvicorn", "scripts.serve:app", "--host", "0.0.0.0", "--port", "8000"]
```

### docker-compose

```yaml
version: "3.9"
services:
  llm-server:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./checkpoints:/app/checkpoints
      - ./tokenizer:/app/tokenizer
    environment:
      - CUDA_VISIBLE_DEVICES=0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

## ONNX Export

For CPU deployment or edge devices:

```python
import torch
from src.model.model import ReasoningLLMForCausalLM

model = ReasoningLLMForCausalLM.from_pretrained("checkpoints/step_25000")
dummy = torch.randint(0, 16000, (1, 64))

torch.onnx.export(
    model,
    dummy,
    "reasoning_llm.onnx",
    input_names=["input_ids"],
    output_names=["logits"],
    dynamic_axes={"input_ids": {0: "batch", 1: "seq_len"}},
    opset_version=17
)
```

## Monitoring

Once deployed, track these metrics:

| Metric | What it measures | Alert threshold |
|--------|-----------------|-----------------|
| **p50 latency** | Median generation time | > 5 seconds |
| **p99 latency** | Worst-case generation time | > 15 seconds |
| **Throughput** | Requests per second | < 1 RPS |
| **Error rate** | Failed requests / total | > 1% |
| **GPU memory** | VRAM utilization | > 90% |

## Hardware Requirements

| Deployment Scale | GPU | RAM | Storage | Users |
|-----------------|-----|-----|---------|-------|
| Local dev | Any with 4 GB | 8 GB | 2 GB | 1 |
| Small API | RTX 3060 (12 GB) | 16 GB | 10 GB | ~10 concurrent |
| Production | RTX 3090 / A10 (24 GB) | 32 GB | 50 GB | ~50 concurrent |
| High traffic | A100 (80 GB) | 64 GB | 100 GB | ~200 concurrent |

---

*See `docs/INFERENCE_GUIDE.md` for generation parameter details and `SCALING_GUIDE.md` for larger model presets.*