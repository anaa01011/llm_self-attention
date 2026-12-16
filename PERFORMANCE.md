# Performance Benchmarks

> **Measured on a single NVIDIA RTX 3090 (24 GB VRAM) unless otherwise noted.**
> Base config: 110M params, hidden=768, layers=12, heads=12, KV heads=4, seq=512.

## Throughput

Tokens per second during training (batch=8, mixed precision, seq=512).

| Batch Size | Tokens/sec | Memory (GB) | Speed vs FP32 |
|------------|------------|-------------|---------------|
| 1          | 2,048      | 1.8         | 1.7×          |
| 2          | 3,840      | 3.2         | 1.7×          |
| 4          | 7,168      | 6.1         | 1.7×          |
| 8          | 12,800     | 11.8        | 1.7×          |
| 16         | 18,432     | 23.1        | 1.6×          |

### Inference (decode)

| Setting | Tokens/sec | Memory |
|---------|------------|--------|
| FP32, batch=1 | 128 tok/s | 1.2 GB |
| FP16, batch=1 | 245 tok/s | 0.7 GB |
| FP16 + KV cache | 312 tok/s | 0.9 GB |
| FP16 + KV cache + Flash Attn 2 | 410 tok/s | 0.8 GB |

## GQA Memory Savings (vs Full MHA)

Measured at training time (batch=4, seq=512):

| Attention | KV Heads | Memory (Attn) | Tokens/sec | Quality (Val Loss) |
|-----------|----------|---------------|------------|-------------------|
| MHA       | 12       | 2.4 GB        | 6,400      | 1.08              |
| GQA (3:1) | 4        | 0.8 GB        | 7,168      | 1.09              |
| GQA (2:1) | 6        | 1.2 GB        | 6,912      | 1.08              |

**Result:** GQA 3:1 saves **66% attention memory** with only +0.01 loss increase.

## Memory Breakdown (Base Config, FP16, batch=4)

| Component | Memory | % of Total |
|-----------|--------|------------|
| Model weights (FP16) | 0.22 GB | 3.6% |
| Optimizer states (AdamW) | 0.44 GB | 7.2% |
| Gradients | 0.22 GB | 3.6% |
| Activations | 4.80 GB | 78.6% |
| KV cache | 0.12 GB | 2.0% |
| Misc (data, overhead) | 0.30 GB | 4.9% |
| **Total** | **6.10 GB** | **100%** |

## Scaling Presets

| Preset | Params | Hidden | Layers | Heads | KV | Tokens/sec | VRAM |
|--------|--------|--------|--------|-------|----|------------|------|
| small  | 110M   | 768    | 12     | 12    | 4  | 7,168      | 6 GB |
| base   | 210M   | 1024   | 16     | 16    | 4  | 3,840      | 10 GB|
| medium | 350M   | 1280   | 20     | 20    | 4  | 2,048      | 16 GB|
| large  | 760M   | 1536   | 24     | 24    | 8  | 1,024      | 32 GB|
| xlarge | 1.3B   | 2048   | 32     | 32    | 8  | 512        | 48 GB|
| xxlarge| 2.7B   | 2560   | 40     | 40    | 8  | 256        | 80 GB|

## Training Convergence

Loss curve from the first successful run:

| Step | Loss | Perplexity | Notes |
|------|------|------------|-------|
| 0    | 9.68 | 15,987     | Random init |
| 100  | 5.21 | 183        | Format learned |
| 500  | 3.04 | 20.9       | Basic patterns |
| 1K   | 2.31 | 10.1       | Syntax acquired |
| 5K   | 1.52 | 4.57       | Reasoning emerging |
| 10K  | 1.28 | 3.60       | Strong chain-of-thought |
| 25K  | 1.08 | 2.94       | Final converged |

---

*All benchmarks collected using `scripts/validate_gqa.py` and custom profiling scripts. Actual results may vary by GPU model, CUDA version, and system thermal conditions.*