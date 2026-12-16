# 📏 Scaling Guide — Deep Reasoning LLM

> How to scale the model from **138M to 2.7B parameters** using the built-in preset system.

---

## 📋 Table of Contents

- [The Presets](#-the-presets)
- [Training Adjustments Per Preset](#-training-adjustments-per-preset)
- [Choosing the Right Preset](#-choosing-the-right-preset)
- [How to Use a Preset](#-how-to-use-a-preset)
- [Preset vs Config Override](#-preset-vs-config-override)
- [VRAM Deep Dive](#-vram-deep-dive)
- [Beyond the Presets](#-beyond-the-presets)
- [Performance Expectations](#-performance-expectations)
- [Common Pitfalls](#-common-pitfalls)

---

## 📊 The Presets

Five presets are defined in `configs/scaling_presets.yaml`. Each is a drop-in scaling configuration that adjusts **hidden size, layers, attention heads, intermediate size, and max sequence length** together.

### Specs Comparison

| Preset | Params | Hidden | Layers | Q Heads | KV Heads | Intermediate | Max Seq | VRAM (FP32) | VRAM (BF16) |
|--------|--------|--------|--------|---------|----------|-------------|---------|-------------|-------------|
| **Small** | 138M | 768 | 12 | 12 | 4 | 3072 | 512 | ~1.7 GB | ~0.9 GB |
| **Medium** | ~350M | 1024 | 24 | 16 | 8 | 4096 | 1024 | ~4.2 GB | ~2.1 GB |
| **Large** | ~760M | 1536 | 24 | 16 | 8 | 6144 | 2048 | ~9.1 GB | ~4.6 GB |
| **XLarge** | ~1.3B | 2048 | 24 | 32 | 8 | 8192 | 2048 | ~15.6 GB | ~7.8 GB |
| **XXLarge** | ~2.7B | 2560 | 32 | 32 | 8 | 10240 | 4096 | ~32.4 GB | ~16.2 GB |

### KV Head Counts (GQA)

The GQA ratio shifts across presets to balance quality and cache efficiency:

| Preset | Q Heads | KV Heads | Ratio | KV Cache per token |
|--------|---------|----------|-------|-------------------|
| Small | 12 | 4 | 3:1 | 4 × hidden_size |
| Medium | 16 | 8 | 2:1 | 8 × hidden_size |
| Large | 16 | 8 | 2:1 | 8 × hidden_size |
| XLarge | 32 | 8 | 4:1 | 8 × hidden_size |
| XXLarge | 32 | 8 | 4:1 | 8 × hidden_size |

> **Note:** KV heads max out at 8 after Medium — further scaling only adds query heads. This keeps the KV cache tractable at larger sizes.

---

## ⚙️ Training Adjustments Per Preset

When you scale up, several hyperparameters need to change:

| Parameter | Small → Medium | Medium → Large | Large → XLarge | XLarge → XXLarge |
|-----------|---------------|---------------|---------------|-----------------|
| **Batch size** | ↓ 50% | ↓ 50% | ↓ 50% | ↓ 50% |
| **Learning rate** | 3e-4 | 2e-4 | 1.5e-4 | 1e-4 |
| **Warmup steps** | 2000 | 2000 | 3000 | 4000 |
| **Grad accumulation** | 1× | 2× | 4× | 8× |
| **Max grad norm** | 1.0 | 1.0 | 0.5 | 0.5 |
| **Weight decay** | 0.1 | 0.1 | 0.1 | 0.1 |

**Why these changes?**
- **Batch size ↓** — larger models need more parameters per batch, so micro-batch shrinks to fit VRAM
- **Grad accumulation ↑** — compensates for smaller micro-batches to maintain effective batch size
- **LR ↓** — larger models have higher variance gradients; smaller updates keep training stable
- **Warmup ↑** — more parameters need more steps to find a stable direction
- **Grad norm ↓** — larger models are more prone to gradient explosions

### Effective Batch Size

The formula: `micro_batch × gradient_accumulation_steps × (parallel GPUs)`

Recommended effective batch sizes:

| Preset | Micro-batch | Grad Accum | Effective Batch | Total Tokens / Step |
|--------|-------------|------------|-----------------|---------------------|
| Small | 8 | 1 | 8 | 4,096 |
| Medium | 4 | 2 | 8 | 8,192 |
| Large | 2 | 4 | 8 | 16,384 |
| XLarge | 1 | 8 | 8 | 16,384 |
| XXLarge | 1 | 16 | 8 | 32,768 |

---

## 🎯 Choosing the Right Preset

### Decision Flow

```
What hardware do you have?
├── Consumer GPU (8–16 GB VRAM)
│   └── Small or Medium ✅
├── Pro GPU (24–48 GB VRAM)
│   └── Large or XLarge ✅
├── Multi-GPU / A100 (80+ GB)
│   └── XLarge or XXLarge ✅
└── CPU / Mac MPS
    └── Small ✅ (Medium is borderline)
```

### Recommendation by Goal

| Goal | Preset | Why |
|------|--------|-----|
| **Learning / prototyping** | Small | Fast iteration, trains in hours |
| **Domain-specific fine-tuning** | Medium | Good quality, fits single GPU |
| **Production reasoning** | Large | Best quality-to-cost ratio |
| **SOTA research** | XLarge / XXLarge | Requires distributed training |

---

## 🚀 How to Use a Preset

### Basic usage

```bash
# Train with Small (default — no preset flag needed)
python scripts/train.py --config configs/base_config.yaml

# Train with a specific preset
python scripts/train.py --config configs/base_config.yaml --preset medium

python scripts/train.py --config configs/base_config.yaml --preset large

python scripts/train.py --config configs/base_config.yaml --preset xlarge

python scripts/train.py --config configs/base_config.yaml --preset xxlarge
```

### Quick test with a preset

```bash
# Override config AND use a preset together
python scripts/train.py --config configs/test_config.yaml --preset medium --max_steps 100
```

### Switching presets mid-project

You **cannot** resume a Small checkpoint with a Medium config — the weight shapes don't match. To switch:

1. Train a Small model to convergence
2. Use the Small model to **generate training data** (or collect more data)
3. Start a fresh Medium training with the new data

This is known as **knowledge distillation** or **data augmentation via model**.

---

## 🔧 Preset vs Config Override

The preset system works by merging:

```
scaling_presets.yaml[preset] OVERRIDES base_config.yaml model section
```

### Precedence (highest to lowest)

1. **Command-line `--override` flags** (e.g. `--hidden_size 2048`)
2. **`--preset` flag** (e.g. `--preset large`)
3. **`base_config.yaml` defaults**

### Example

```bash
# Start with Large preset, but override sequence length
python scripts/train.py --config configs/base_config.yaml --preset large \
    --override max_position_embeddings=4096
```

This gives you a Large model with extended context (if your hardware can handle it).

---

## 🧮 VRAM Deep Dive

### Where does the memory go?

| Component | Fraction of total | Notes |
|-----------|------------------|-------|
| Model parameters | ~40% | Weights + biases |
| Optimizer states | ~30% | AdamW: 2× params (momentum + variance) |
| Activations | ~20% | Intermediate tensors during forward/backward |
| KV cache | ~5–10% | Grows with sequence length and batch size |
| Overhead | ~5% | CUDA context, temporary buffers |

### KV Cache Growth

At **Medium** preset with **batch size 4** and **seq length 1024**:

```
KV cache size = 2 × batch × seq_len × num_kv_heads × head_dim × dtype_bytes
              = 2 × 4 × 1024 × 8 × 64 × 2 (BF16)
              = ~8 MB per layer
              = ~192 MB total (24 layers)
```

At **XXLarge** with **batch size 1** and **seq length 4096**:

```
KV cache = 2 × 1 × 4096 × 8 × 80 × 2
         = ~10.5 MB per layer
         = ~336 MB total (32 layers)
```

### Memory per Preset (Batch Size 1, Seq Length = Max)

| Preset | Params (BF16) | Optimizer (BF16) | Activations (est.) | KV Cache | Total (approx.) |
|--------|--------------|------------------|-------------------|----------|-----------------|
| Small | 276 MB | 552 MB | ~200 MB | ~24 MB | ~1.0 GB |
| Medium | 700 MB | 1.4 GB | ~400 MB | ~192 MB | ~2.7 GB |
| Large | 1.5 GB | 3.0 GB | ~800 MB | ~384 MB | ~5.7 GB |
| XLarge | 2.6 GB | 5.2 GB | ~1.2 GB | ~336 MB | ~9.3 GB |
| XXLarge | 5.4 GB | 10.8 GB | ~2.5 GB | ~336 MB | ~19.0 GB |

> Add **~20–30%** for CUDA overhead and temporary buffers. These are single-batch estimates — multiply by batch size for your actual usage.

---

## 🧪 Beyond the Presets

### Creating a Custom Preset

Add a new entry in `configs/scaling_presets.yaml`:

```yaml
# My custom preset (~500M parameters)
custom_500m:
  model:
    hidden_size: 1280
    num_hidden_layers: 20
    num_attention_heads: 20
    num_kv_heads: 8          # GQA — 20:8 = 2.5:1 ratio
    intermediate_size: 5120  # 4× hidden_size (SwiGLU convention)
    vocab_size: 50000
    max_position_embeddings: 1024
```

Then use it:

```bash
python scripts/train.py --config configs/base_config.yaml --preset custom_500m
```

### Extending Max Sequence Length

RoPE is inherently extensible — you can train at 512 tokens and later fine-tune at 2048:

```bash
# Train at Small (512 context)
python scripts/train.py --config configs/base_config.yaml --preset small

# Fine-tune with longer context (needs more data)
python scripts/train.py --config configs/base_config.yaml --preset small \
    --override max_position_embeddings=2048 \
    --resume checkpoints/small_final.pt
```

**Caveat:** The model has never seen positions > 512, so expect a temporary quality drop. Train for a few hundred extra steps at the longer context to adapt.

### Adjusting GQA Ratio

You can change the KV head count independently:

```yaml
# Medium preset with more KV heads (faster but bigger cache)
medium_fast:
  model:
    hidden_size: 1024
    num_hidden_layers: 24
    num_attention_heads: 16
    num_kv_heads: 12          # Changed from 8 → 12 (1.33:1 ratio)
    intermediate_size: 4096
    vocab_size: 50000
    max_position_embeddings: 1024
```

| KV Heads | Ratio | Quality | KV Cache Size | Speed |
|----------|-------|---------|---------------|-------|
| 4 | 3:1 | Lower | Smallest | Fastest |
| 8 | 2:1 | Good | Medium | Fast |
| 16 | 1:1 (MHA) | Best | Largest | Slower |

---

## ⏱ Performance Expectations

### Training Time Estimates (Single A100 80GB)

| Preset | Tokens per Step | Steps to Convergence | Total Time |
|--------|----------------|----------------------|------------|
| Small | 4,096 | ~50,000 | ~8 hours |
| Medium | 8,192 | ~75,000 | ~24 hours |
| Large | 16,384 | ~100,000 | ~3 days |
| XLarge | 16,384 | ~150,000 | ~7 days |
| XXLarge | 32,768 | ~200,000 | ~14 days |

> Times assume effective batch size of 8 across all presets (adjusted via gradient accumulation). Real times vary by GPU, data size, and convergence criteria.

### Loss Curve Expectations

```
Loss
│
│  ╱
│ ╱  Phase 1: Rapid drop (format learning)
│╱
│──────────────────────────────────
│\  Phase 2: Gradual improvement (reasoning quality)
│ \_____________________________
│
└──────────────────────────────→ Steps
```

- **Phase 1 (0–100 steps):** Loss drops sharply as the model learns token format and basic patterns
- **Phase 2 (100+ steps):** Gradual decrease as reasoning quality improves
- **Expected loss floor:** ~1.5–2.0 for Small, ~1.2–1.8 for larger presets (depends on data complexity)

### Inference Throughput (Tokens/sec, BF16, Batch Size 1)

| Preset | GPU (A100) | GPU (RTX 4090) | Mac MPS | CPU |
|--------|-----------|---------------|---------|-----|
| Small | ~800 t/s | ~400 t/s | ~100 t/s | ~20 t/s |
| Medium | ~400 t/s | ~200 t/s | ~40 t/s | ~8 t/s |
| Large | ~200 t/s | ~100 t/s | — | — |
| XLarge | ~100 t/s | ~50 t/s | — | — |
| XXLarge | ~50 t/s | — | — | — |

---

## ⚠️ Common Pitfalls

### 1. Out of Memory (OOM)

```
RuntimeError: CUDA out of memory.
```

**Causes:** Batch size too large for the preset, or sequence length exceeds max.

**Fixes:**
- Halve the micro-batch size
- Increase `gradient_accumulation_steps` to compensate
- Reduce `max_position_embeddings` temporarily
- Use a smaller preset
- Enable gradient checkpointing (if implemented)

### 2. NaN Loss

```
Loss: nan
```

**Causes:** Learning rate too high for the preset, or gradient explosion.

**Fixes:**
- Reduce learning rate (try 0.5× or 0.25×)
- Lower `max_grad_norm` (try 0.5)
- Increase warmup steps
- Check for bad data (empty sequences, extreme outliers)

### 3. Slow Training

```
3 it/s → 0.5 it/s after scaling
```

**Causes:** Sequence length increased dramatically, or GQA not reducing KV compute as expected.

**Fixes:**
- Flash Attention 2 scales as O(n) in memory, but O(n²) in compute — longer sequences are inherently slower
- Reduce sequence length for initial training, fine-tune longer later
- Check that Flash Attention is actually enabled (PyTorch ≥ 2.0)

### 4. Repetitive / Low-Quality Generation

**Causes:** Model is too small for the task, undertrained, or overfitting.

**Fixes:**
- Train for more steps
- Add more diverse training data
- Increase `temperature` during inference (try 0.8–1.0)
- Use a larger preset
- Check the Expert Iteration filter — it may be too aggressive

### 5. Tokenizer Mismatch

```
RuntimeError: embedding size mismatch
```

**Causes:** You trained a tokenizer with a different vocab size than the config expects.

**Fixes:**
- Update `vocab_size` in the preset to match your tokenizer
- Or retrain the tokenizer with the preset's expected vocab size
- The default presets use `vocab_size: 50000`

---

## 📐 Formula Reference

### Parameter Count

For a transformer with `L` layers, hidden size `d`, intermediate `d_ff`, vocab `V`, max seq `T`:

```
Embedding:      V × d
Per layer:
  Attention:    4 × d² + 2 × d × d_kv         (Q, K, V, O projections + RoPE)
  FFN:          2 × d × d_ff                   (SwiGLU: gate + up, then down)
  LayerNorm:    2 × d                           (pre-attention + pre-FFN)
Total ≈ L × (4d² + 2d·d_ff + 2d) + V·d + T·d   (positional embeddings)
```

### Memory (BF16 Training)

```
Parameters:      2 × N_params       (bytes)
Optimizer:       4 × N_params       (AdamW: 2 states × 2 bytes each)
Gradients:       2 × N_params       (same as params)
Activations:     ~0.5–1× N_params   (varies with batch size and seq len)
Total ≈ 8–9 × N_params bytes
```

### FLOPs per Token

```
Attention:   4 × T × d × n_heads × head_dim + 4 × T² × n_heads
FFN:         4 × d × d_ff
Total:       L × (Attention + FFN) FLOPs per token
```

---

> **Tip:** Start with **Small** to validate your data and training pipeline. It takes hours, not days, and you'll learn everything about the process before committing to a larger preset.