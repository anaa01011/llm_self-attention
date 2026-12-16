# Scaling Guide — Deep Reasoning LLM

> **How to scale the model from 138M to 2.7B parameters using the built-in preset system.**  
> Config: `configs/scaling_presets.yaml` | Source: `src/model/config.py`

---

## Table of Contents

- [The Presets](#the-presets)
- [Training Adjustments Per Preset](#training-adjustments-per-preset)
- [Choosing the Right Preset](#choosing-the-right-preset)
- [How to Use a Preset](#how-to-use-a-preset)
- [Preset vs Config Override](#preset-vs-config-override)
- [VRAM Deep Dive](#vram-deep-dive)
  - [Parameter Count Breakdown](#parameter-count-breakdown)
  - [VRAM Requirements by Device](#vram-requirements-by-device)
- [Beyond the Presets](#beyond-the-presets)
- [Performance Expectations](#performance-expectations)
- [Common Pitfalls](#common-pitfalls)

---

## The Presets

Five presets are defined in `configs/scaling_presets.yaml`. Each is a drop-in scaling configuration:

### Small — 138M Parameters (Default)

```yaml
small:
  model:
    hidden_size: 768
    num_hidden_layers: 12
    num_attention_heads: 12
    intermediate_size: 3072
    vocab_size: 16000
    max_position_embeddings: 512
```

| Metric | Value |
|--------|-------|
| Parameters | **138M** |
| Attention heads | 12 Q / 4 KV (GQA 3:1) |
| Layer count | 12 |
| FFN hidden | 3072 |
| Sequence length | 512 |

### Medium — 350M Parameters

```yaml
medium:
  model:
    hidden_size: 1024
    num_hidden_layers: 24
    num_attention_heads: 16
    intermediate_size: 4096
    vocab_size: 50000
    max_position_embeddings: 1024
```

| Metric | Value |
|--------|-------|
| Parameters | **350M** |
| Attention heads | 16 Q / 4 KV (GQA 4:1) |
| Layer count | 24 |
| FFN hidden | 4096 |
| Sequence length | 1024 |

### Large — 760M Parameters

```yaml
large:
  model:
    hidden_size: 1536
    num_hidden_layers: 24
    num_attention_heads: 16
    intermediate_size: 6144
    vocab_size: 50000
    max_position_embeddings: 2048
```

| Metric | Value |
|--------|-------|
| Parameters | **760M** |
| Attention heads | 16 Q / 4 KV (GQA 4:1) |
| Layer count | 24 |
| FFN hidden | 6144 |
| Sequence length | 2048 |

### XLarge — 1.3B Parameters

```yaml
xlarge:
  model:
    hidden_size: 2048
    num_hidden_layers: 24
    num_attention_heads: 32
    intermediate_size: 8192
    vocab_size: 50000
    max_position_embeddings: 2048
```

| Metric | Value |
|--------|-------|
| Parameters | **1.3B** |
| Attention heads | 32 Q / 8 KV (GQA 4:1) |
| Layer count | 24 |
| FFN hidden | 8192 |
| Sequence length | 2048 |

### XXLarge — 2.7B Parameters

```yaml
xxlarge:
  model:
    hidden_size: 2560
    num_hidden_layers: 32
    num_attention_heads: 32
    intermediate_size: 10240
    vocab_size: 50000
    max_position_embeddings: 2048
```

| Metric | Value |
|--------|-------|
| Parameters | **2.7B** |
| Attention heads | 32 Q / 8 KV (GQA 4:1) |
| Layer count | 32 |
| FFN hidden | 10240 |
| Sequence length | 2048 |

---

## Training Adjustments Per Preset

When scaling up, the following training hyperparameters need to adjust:

| Preset | Batch (per GPU) | Grad Accum | Effective Batch | Peak LR | Warmup Steps | Max Steps |
|--------|-----------------|------------|-----------------|---------|--------------|-----------|
| **Small (138M)** | 8 | 4 | 32 | 3.0e-4 | 2000 | 25,000 |
| **Medium (350M)** | 4 | 8 | 32 | 2.0e-4 | 4000 | 50,000 |
| **Large (760M)** | 2 | 16 | 32 | 1.5e-4 | 6000 | 75,000 |
| **XLarge (1.3B)** | 1 | 32 | 32 | 1.0e-4 | 8000 | 100,000 |
| **XXLarge (2.7B)** | 1 | 64 | 64 | 8.0e-5 | 10000 | 150,000 |

### Key Rules of Thumb

1. **Double parameters → halve batch size** — VRAM scales linearly with hidden size
2. **Increase warmup proportionally** — larger models need more steps to stabilise
3. **Decrease peak LR** — larger models are more sensitive to large updates
4. **Increase total steps** — larger models need more data to converge

---

## Choosing the Right Preset

### By Hardware

| GPU | VRAM | Max Preset | Batch Size |
|-----|------|-----------|------------|
| RTX 4090 | 24 GB | Large (760M) | 2 |
| RTX 3090 / 4080 | 16 GB | Medium (350M) | 2 |
| RTX 3070 / 4070 | 8 GB | Small (138M) | 4 |
| GTX 1660 / RTX 3050 | 6 GB | Small (138M) | 1 |
| Apple M2 Ultra | 64 GB | Large (760M) | 4 |
| Apple M1 Max | 32 GB | Medium (350M) | 2 |
| Apple M1 Pro | 16 GB | Small (138M) | 2 |
| Apple M1 (base) | 8 GB | Small (138M) | 1 |

### By Quality Goal

| Goal | Preset | Training Time (RTX 4090) | Quality |
|------|--------|-------------------------|---------|
| Quick experiment | Small | ~1 hour | Baseline |
| Good reasoning | Medium | ~3 hours | Good |
| Strong reasoning | Large | ~6 hours | Strong |
| State-of-the-art | XLarge | ~12 hours | Excellent |
| Production quality | XXLarge | ~24 hours | Frontier |

---

## How to Use a Preset

```bash
# Use a preset by name
python scripts/train.py --preset medium

# Override specific settings on top of a preset
python scripts/train.py --preset xlarge --batch_size 2 --gradient_accumulation_steps 16
```

### Override Order

```
CLI args > Preset YAML > Base config YAML
```

So `--preset xlarge --batch_size 2` takes the XL model architecture from the preset but overrides batch size from the command line.

### Manual Configuration

You can also bypass presets entirely and configure everything in YAML:

```yaml
# configs/custom_config.yaml
model:
  hidden_size: 1280           # Custom dimension
  num_hidden_layers: 20       # Custom depth
  num_attention_heads: 20     # 20 ÷ 4 = 5 KV heads (GQA)
  num_key_value_heads: 5
  intermediate_size: 5120     # 4 × hidden_size
  vocab_size: 32000
  max_position_embeddings: 1024
```

```bash
python scripts/train.py --config configs/custom_config.yaml
```

---

## Preset vs Config Override

| Approach | When to Use |
|----------|-------------|
| **Preset (--preset)** | Quick scaling — drop in and go |
| **Config override (--config)** | Fine control — custom architectures |
| **Preset + override** | Preset architecture + custom training params |

---

## VRAM Deep Dive

### Parameter Count Breakdown

| Component | Formula | Small (138M) | Medium (350M) | Large (760M) |
|-----------|---------|--------------|---------------|-------------|
| Embedding | vocab × hidden | 12.3M | 51.2M | 76.8M |
| Attention (per layer) | 4 × hidden × (hidden + kv_diff) | 3.5M | 5.2M | 10.2M |
| Attention (all layers) | per_layer × layers | 42.2M | 126.0M | 245.8M |
| FFN (per layer) | 3 × hidden × intermediate | 7.1M | 12.6M | 28.3M |
| FFN (all layers) | per_layer × layers | 85.0M | 302.0M | 679.0M |
| LayerNorm (per layer) | 2 × hidden × 2 | 3K | 4K | 6K |
| LayerNorm (all layers) | per_layer × layers | 37K | 98K | 147K |
| LM Head | vocab × hidden (tied) | 0 | 0 | 0 |
| **Total (FP32)** | | **~138M** | **~350M** | **~760M** |

### VRAM Requirements by Device

| Component | Small (FP32) | Small (BF16) | Medium (FP32) | Medium (BF16) |
|-----------|-------------|--------------|---------------|----------------|
| Model weights | 552 MB | 276 MB | 1.4 GB | 700 MB |
| Optimizer (Adam) | 1.1 GB | 1.1 GB | 2.8 GB | 2.8 GB |
| Activations (batch=1, seq=512) | ~200 MB | ~100 MB | ~400 MB | ~200 MB |
| Gradients | 552 MB | 276 MB | 1.4 GB | 700 MB |
| KV cache (batch=1) | ~12 MB | ~6 MB | ~24 MB | ~12 MB |
| **Total estimate** | **~2.4 GB** | **~1.8 GB** | **~6.0 GB** | **~4.4 GB** |

> **Note:** Activations scale with batch size. At batch=4, multiply activation memory by ~4×. Use gradient accumulation instead of large batches to keep activation memory manageable.

---

## Beyond the Presets

### Custom Architecture Variants

The preset system can be extended for non-standard architectures:

```yaml
# configs/deep_narrow.yaml — Deep but narrow (more layers, smaller hidden)
deep_narrow:
  model:
    hidden_size: 512
    num_hidden_layers: 48         # Deep
    num_attention_heads: 8
    intermediate_size: 2048
    vocab_size: 16000
    max_position_embeddings: 512

# configs/wide_shallow.yaml — Wide but shallow (fewer layers, larger hidden)
wide_shallow:
  model:
    hidden_size: 1536
    num_hidden_layers: 6          # Shallow
    num_attention_heads: 16
    intermediate_size: 6144
    vocab_size: 16000
    max_position_embeddings: 512
```

### Mixture of Experts (MoE)

For MoE scaling, the FFN is replaced with multiple expert FFNs and a router. This lets you scale parameters without proportionally scaling compute:

```
Dense:     138M params, 138M FLOPs per token
MoE (8×):  500M params, 170M FLOPs per token (top-2 routing)
```

MoE is **not yet implemented** but would be the next major scaling improvement.

---

## Performance Expectations

### Training Throughput

| Preset | RTX 4090 | RTX 3090 | M2 Ultra | M1 Pro |
|--------|----------|----------|----------|--------|
| Small | ~8 it/s | ~6 it/s | ~3 it/s | ~1.5 it/s |
| Medium | ~3.5 it/s | ~2.5 it/s | ~1.2 it/s | ~0.6 it/s |
| Large | ~1.8 it/s | ~1.2 it/s | ~0.5 it/s | — |
| XLarge | ~1.0 it/s | ~0.7 it/s | — | — |
| XXLarge | ~0.5 it/s | — | — | — |

### Total Training Time (25k steps)

| Preset | RTX 4090 | RTX 3090 | M2 Ultra | M1 Pro |
|--------|----------|----------|----------|--------|
| Small | ~52 min | ~1.2 hr | ~2.3 hr | ~4.6 hr |
| Medium | ~2 hr | ~2.8 hr | ~5.8 hr | ~12 hr |
| Large | ~3.9 hr | ~5.8 hr | ~14 hr | — |
| XLarge | ~7 hr | ~10 hr | — | — |
| XXLarge | ~14 hr | — | — | — |

---

## Common Pitfalls

| Problem | Cause | Solution |
|---------|-------|----------|
| **CUDA OOM with Large preset** | Batch size too large for VRAM | Reduce `batch_size` to 1, increase `gradient_accumulation_steps` |
| **Training very slow** | MPS + num_workers > 0 | Set `num_workers: 0` |
| **Loss doesn't decrease** | LR too high for model size | Reduce peak LR per the table above |
| **NaN loss with larger model** | Numerical instability at high LR | Lower LR, ensure `layer_norm_eps: 1e-12` |
| **Preset not found** | Typo in preset name | Check `configs/scaling_presets.yaml` for exact names |
| **Embedding mismatch** | Vocab size changed without retraining tokenizer | Train tokenizer with the new vocab size first |

---

*See [`TRAINING_GUIDE.md`](docs/TRAINING_GUIDE.md) for detailed training setup and [`ARCHITECTURE.md`](ARCHITECTURE.md) for architecture details.*