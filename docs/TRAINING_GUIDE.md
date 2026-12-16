# Training Guide — Deep Reasoning LLM

> **Complete walkthrough for training, monitoring, checkpointing, and tuning.**  
> Source: `src/training/trainer.py` | Script: `scripts/train.py` | Config: `configs/base_config.yaml`

---

## Table of Contents

- [Training Lifecycle](#training-lifecycle)
- [Quick Start: Smoke Test](#quick-start-smoke-test)
- [Configuration Deep Dive](#configuration-deep-dive)
  - [Batch Size & Gradient Accumulation](#batch-size--gradient-accumulation)
  - [Learning Rate Schedule](#learning-rate-schedule)
  - [Optimizer Settings](#optimizer-settings)
  - [Mixed Precision](#mixed-precision)
- [Training Loop Internals](#training-loop-internals)
  - [Step-by-Step Flow](#step-by-step-flow)
  - [Loss Computation](#loss-computation)
  - [Gradient Clipping](#gradient-clipping)
  - [Evaluation](#evaluation)
- [Checkpointing Strategy](#checkpointing-strategy)
  - [Local Checkpoints](#local-checkpoints)
  - [HuggingFace Hub Upload](#huggingface-hub-upload)
  - [Resuming Training](#resuming-training)
- [Monitoring & Logging](#monitoring--logging)
  - [Console Output](#console-output)
  - [TensorBoard](#tensorboard)
  - [WandB](#wandb)
- [Loss Curve Analysis](#loss-curve-analysis)
- [Scaling Across Model Sizes](#scaling-across-model-sizes)
- [Hardware-Specific Tuning](#hardware-specific-tuning)
  - [CUDA GPU](#cuda-gpu)
  - [Apple Silicon (MPS)](#apple-silicon-mps)
  - [CPU-Only](#cpu-only)
- [Troubleshooting Common Issues](#troubleshooting-common-issues)

---

## Training Lifecycle

```
1. Config Loading
    │
2. Seed & Tokenizer Setup
    │
3. Model Initialization
    │
4. Data Loading
    │
5. Trainer Initialization
    │
6. Training Loop ──────────────────────┐
    │  ├── Forward pass                │
    │  ├── Loss computation            │ (every N steps)
    │  ├── Backward pass               │
    │  ├── Gradient accumulation       │
    │  ├── Optimizer step              │
    │  └── Logging                     │
    │                                  │
    ├── Evaluation ────────────────────┤ (every eval_steps)
    │    └── Compute eval loss          │
    │                                  │
    ├── Checkpoint ────────────────────┤ (every save_steps)
    │    └── Save model + optimizer     │
    │                                  │
    └── Expert Iteration ──────────────┘ (every step, interleaved)
         └── Generate → Filter → Train
```

---

## Quick Start: Smoke Test

Before full training, run the **30-second smoke test** to verify everything is wired correctly:

```bash
python scripts/train.py --config configs/test_config.yaml
```

The test config creates a tiny model (128 hidden, 2 layers, 1000 vocab) and runs 50 steps on dummy data. You should see:

```
[2026-12-16 12:00:00] Step      5/50 | Loss: 9.8723 | LR: 1.5e-04 | Speed: 3.2 it/s
[2026-12-16 12:00:02] Step     10/50 | Loss: 8.6541 | LR: 3.0e-04 | Speed: 3.1 it/s
...
[2026-12-16 12:00:12] Step     50/50 | Loss: 5.4321 | LR: 3.0e-04 | Speed: 3.3 it/s
✓ Training completed successfully!
```

If the smoke test passes, you're ready for full training.

---

## Configuration Deep Dive

### Batch Size & Gradient Accumulation

The **effective batch size** is the product of per-device batch and accumulation steps:

```
effective_batch = batch_size × gradient_accumulation_steps
```

From the default config:
```yaml
batch_size: 8                     # Samples per forward pass
gradient_accumulation_steps: 4    # Accumulate over N steps
# Effective batch: 8 × 4 = 32
```

**Why accumulation?** Larger batch sizes produce more stable gradients and better convergence. But GPU memory limits per-device batch size. Gradient accumulation simulates a larger batch without increasing memory:

```
Step 1: forward(batch[0:7])   → loss1 → backward → store gradients
Step 2: forward(batch[8:15])  → loss2 → backward → accumulate gradients
Step 3: forward(batch[16:23]) → loss3 → backward → accumulate gradients
Step 4: forward(batch[24:31]) → loss4 → backward → accumulate gradients
Step 5: optimizer.step()      → apply accumulated gradients
```

**Guidelines:**
- Keep per-device batch size as large as GPU memory allows (memory is proportional to `batch_size × seq_len × hidden_size`)
- Use accumulation to reach an effective batch of **32–128** for language models
- For expert iteration, smaller effective batches (16–32) work better since each sample is more valuable

### Learning Rate Schedule

The default uses **cosine decay** with linear warmup:

```
LR
▲
│
│   Warmup         Cosine Decay
│   ████████████████████████████████████
│   ██                                  ██
│   ██                                    ██
│   ██                                      ██
│   ██                                        ██
│   ██                                          ████████████████
│                                                              min_lr
└──────────────────────────────────────────────────────────────────▶ Steps
0   2000         25000
```

**Parameters:**
```yaml
learning_rate: 3.0e-4       # Peak LR after warmup
warmup_steps: 2000          # Linear increase from 0 to peak
min_lr: 3.0e-5              # Floor (1/10 of peak)
lr_scheduler: "cosine"       # Options: cosine, linear, constant
```

**Why cosine?** Cosine decay naturally reduces the LR as training progresses, allowing fine-grained convergence. It outperforms linear decay and step decay for transformer language models.

**Peak LR guidelines by model size:**

| Model Size | Peak LR | Warmup | Notes |
|-----------|---------|--------|-------|
| 138M (small) | 3e-4 | 2000 | Default |
| 350M (medium) | 2e-4 | 4000 | Lower LR for larger models |
| 760M (large) | 1.5e-4 | 8000 | Needs more warmup |
| 1.3B (xlarge) | 1e-4 | 10000 | Conservative |

### Optimizer Settings

**AdamW** — Adam with decoupled weight decay:

```yaml
optimizer: "adamw"
weight_decay: 0.01
adam_beta1: 0.9
adam_beta2: 0.999
adam_epsilon: 1.0e-8
max_grad_norm: 1.0
```

**Key details:**
- **Weight decay** (0.01): Applied to all parameters except biases and LayerNorm weights. Prevents overfitting by penalising large weights.
- **Beta1 (0.9)**: Exponential decay for the first moment estimate. Standard for NLP.
- **Beta2 (0.999)**: Exponential decay for the second moment estimate. Higher = more stable for sparse gradients.
- **Epsilon (1e-8)**: Prevents division by zero. Lower values give more precise updates.
- **Gradient clipping (1.0)**: Clips gradients to max norm 1.0. Essential for preventing gradient explosion in deep transformers.

### Mixed Precision

```yaml
fp16: false
bf16: true
```

The trainer automatically selects the best precision mode:

| Device | Precision | Mechanism |
|--------|-----------|-----------|
| CUDA with Ampere+ (A100, RTX 3090, 4090) | BF16 | `torch.amp.autocast('cuda', dtype=torch.bfloat16)` |
| CUDA with Volta/Turing (V100, RTX 2080) | FP16 | `torch.amp.autocast('cuda', dtype=torch.float16)` |
| Apple Silicon (MPS) | FP32 | Falls back to full precision (MPS amp support is limited) |
| CPU | FP32 | Full precision |

**Benefits of mixed precision:**
- **2× memory reduction** for most tensors
- **1.5–3× speedup** on compatible hardware
- **No quality loss** — BF16 has the same dynamic range as FP32

---

## Training Loop Internals

### Step-by-Step Flow

From `src/training/trainer.py`:

```python
for step, batch in enumerate(train_dataloader):
    # 1. Move batch to device
    batch = {k: v.to(device) for k, v in batch.items()}

    # 2. Forward pass (with autocast for mixed precision)
    with torch.amp.autocast(device_type=device.type, dtype=precision_dtype):
        outputs = model(**batch)
        loss = outputs.loss / gradient_accumulation_steps

    # 3. Backward pass
    loss.backward()

    # 4. Gradient accumulation check
    if (step + 1) % gradient_accumulation_steps == 0:
        # 5. Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        # 6. Optimizer step
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    # 7. Logging
    if step % logging_steps == 0:
        log_metrics(step, loss, lr, speed)
```

### Loss Computation

The loss is **cross-entropy** between predicted tokens and target tokens:

```python
# From model.py — ReasoningLLMForCausalLM
loss_fct = CrossEntropyLoss()
shift_logits = logits[..., :-1, :].contiguous()
shift_labels = labels[..., 1:].contiguous()
loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
```

**Key detail:** The logits are **shifted** — the model predicts the *next* token at each position. So `logits[i]` predicts `labels[i+1]`. Padding positions (set to `-100` in the dataset) are ignored by the loss function.

**Expected loss range:**

| Training Phase | Loss Range | Notes |
|---------------|-----------|-------|
| Step 0 (random init) | ~10–11 | Random guessing over 16k vocab |
| After 1k steps | ~5–7 | Learning basic patterns |
| After 10k steps | ~3–4 | Syntax and structure learned |
| After 25k steps | ~2–3 | Good language understanding |
| Convergence | ~1.5–2.5 | Depends on data complexity |

### Gradient Clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm=1.0)
```

This rescales all gradients if their combined norm exceeds 1.0:

```
if ||g|| > 1.0:  g' = g / ||g||   (scale down to norm 1)
else:             g' = g           (no change)
```

**Why it matters:** Without clipping, a single bad batch can explode gradients, pushing the model into a region of parameter space from which it can't recover (NaN loss).

### Evaluation

Every `eval_steps`, the trainer runs the model on the evaluation dataset **without gradient computation**:

```python
model.eval()
total_eval_loss = 0
with torch.no_grad():
    for batch in eval_dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        total_eval_loss += outputs.loss.item()
avg_eval_loss = total_eval_loss / len(eval_dataloader)
model.train()
```

**Interpreting eval loss:**
- **Eval loss < train loss:** Model is underfitting (still learning) — normal in early stages
- **Eval loss ≈ train loss:** Good generalisation
- **Eval loss >> train loss:** Overfitting — consider adding dropout, reducing model size, or increasing data

---

## Checkpointing Strategy

### Local Checkpoints

```yaml
checkpointing:
  output_dir: "checkpoints/"
  save_total_limit: 2           # Keep only the 2 most recent
  save_steps: 2500              # Save every 2500 steps
```

Each checkpoint contains:
```
checkpoints/checkpoint-2500/
├── model.safetensors      # Model weights (HF safetensors format)
├── config.json            # Model configuration
├── optimizer.pt           # Optimizer state (for resuming)
├── scheduler.pt           # LR scheduler state
├── training_state.pt      # Step counter, random seed, etc.
└── tokenizer/             # Tokenizer files (copied)
    ├── tokenizer.model
    └── tokenizer_config.json
```

**Save frequency tradeoff:**
- **More frequent** (e.g., every 500 steps): More disk space, but fine-grained recovery
- **Less frequent** (e.g., every 5000 steps): Less I/O overhead, but more work lost on crash

For a 138M model, each checkpoint is ~550 MB (model) + ~50 MB (optimizer).

### HuggingFace Hub Upload

```yaml
checkpointing:
  hub_upload_enabled: true
  hub_repo_id: "anaa01011/reasoning-llm-checkpoints"
  cleanup_after_upload: false
```

When enabled, the trainer uploads checkpoints to HuggingFace Hub. This is particularly useful for Mac users with limited disk space — you can enable `cleanup_after_upload: true` to delete local copies after upload.

**Setup:**
```bash
# Create .env file in project root
echo "HF_TOKEN=hf_your_token_here" > .env
```

The token is read from the `HF_TOKEN` environment variable (or `.env` file) and used for authentication.

### Resuming Training

```bash
python scripts/train.py \
    --config configs/base_config.yaml \
    --resume_from checkpoints/checkpoint-5000
```

The trainer loads:
1. Model weights from `model.safetensors`
2. Optimizer state from `optimizer.pt`
3. LR scheduler state from `scheduler.pt`
4. Training progress from `training_state.pt`

**Auto-resume:** If `resume_from_checkpoint` is set in the config and the path exists, the trainer automatically resumes:

```yaml
checkpointing:
  resume_from_checkpoint: checkpoints/checkpoint-5000
```

---

## Monitoring & Logging

### Console Output

Default logging format:

```
[2026-12-16 14:30:00] Step   1000/25000 | Loss: 4.8723 | LR: 2.8e-04 | Speed: 3.2 it/s
[2026-12-16 14:30:05] Step   1025/25000 | Loss: 4.6541 | LR: 2.8e-04 | Speed: 3.1 it/s
```

| Field | Meaning |
|-------|---------|
| Step | Current step / total steps |
| Loss | Cross-entropy loss (lower = better) |
| LR | Current learning rate |
| Speed | Tokens per second (throughput) |

Every `eval_steps`:

```
═══════════════════════════════════════════════════════════════
Evaluation at step 1000
Eval Loss: 4.2156
Perplexity: 67.82
═══════════════════════════════════════════════════════════════
```

### TensorBoard

Enabled by default. Logs are written to `runs/`:

```bash
tensorboard --logdir runs
```

**Tracked metrics:**
- `loss` — Training loss (scalar)
- `eval_loss` — Evaluation loss (scalar)
- `perplexity` — exp(eval_loss) (scalar)
- `learning_rate` — Current LR (scalar)
- `grad_norm` — Gradient norm before clipping (scalar)
- `weights` — Histogram of all parameters
- `gradients` — Histogram of all gradients

### WandB

Optional. Enable in config:

```yaml
logging:
  wandb_enabled: true
  wandb_project: "deep-reasoning-llm"
```

Requires `WANDB_API_KEY` in `.env` or environment.

---

## Loss Curve Analysis

### What a Healthy Curve Looks Like

```
Loss
│
8.0 ┤ ╲
7.0 ┤  ╲
6.0 ┤   ╲
5.0 ┤    ╲
4.0 ┤     ╲╱╲
3.0 ┤       ╲╱╲
2.0 ┤         ╲╱────────── plateau
│
└────────────────────────── Steps
   0    5k    10k   15k   20k   25k
```

**Phase 1 (Steps 0–2000): Rapid drop**
- Loss falls from ~10 to ~6
- Model learns basic token patterns, word boundaries, simple syntax
- Warmup LR is increasing, so updates get larger each step

**Phase 2 (Steps 2000–10000): Gradual improvement**
- Loss falls from ~6 to ~3.5
- Model learns grammar, longer-range dependencies, reasoning patterns
- LR is at peak and beginning cosine decay

**Phase 3 (Steps 10000–25000): Fine-tuning**
- Loss falls from ~3.5 to ~2.5
- Model refines understanding, specialises in reasoning format
- LR is decaying, making smaller, more precise updates

### Warning Signs

| Pattern | Likely Cause | Fix |
|---------|-------------|-----|
| **Loss plateaus early** (e.g., stuck at 5.0) | LR too low or model too small | Increase LR, increase model size |
| **Loss spikes** | Bad batch, gradient explosion | Check data quality, reduce LR, enable gradient clipping |
| **NaN loss** | Numerical instability | Reduce LR, switch to FP32, check for -inf in data |
| **Loss goes up** | LR too high, overfitting on eval | Reduce LR, increase dropout, add more data |
| **Eval loss >> train loss** | Overfitting | Add dropout, reduce model size, increase data |
| **Very slow decrease** | Model too large for data | Reduce model size or increase training steps |

### With Expert Iteration

Expert Iteration can cause temporary loss **spikes** at phase transition:

```
Step 100 (Phase 1 → Phase 2)
Loss
│
3.5 ┤
3.0 ┤──╲───── normal training
2.5 ┤    ╲
2.0 ┤     ╲──╲── self-generated data introduces distribution shift
1.5 ┤        ╲──╱── model adapts
│
└────────────────── Steps
    90  100  110  120
```

This is **normal and expected**. The model is learning from its own (imperfect) generations, which have a slightly different distribution than the training data. It adapts within 50–100 steps.

---

## Scaling Across Model Sizes

### Config Adjustments

| Preset | batch_size | grad_accum | LR | warmup | max_steps |
|--------|-----------|------------|-----|--------|-----------|
| **Small (138M)** | 8 | 4 | 3e-4 | 2000 | 25000 |
| **Medium (350M)** | 4 | 8 | 2e-4 | 4000 | 50000 |
| **Large (760M)** | 2 | 16 | 1.5e-4 | 8000 | 75000 |
| **XLarge (1.3B)** | 1 | 32 | 1e-4 | 10000 | 100000 |

**Rule of thumb:** Double the parameters → halve the batch size, halve the LR, double the training steps.

### Expected Training Time

| Preset | Device | Steps/sec | Time for 25k steps |
|--------|--------|-----------|-------------------|
| Small (138M) | RTX 4090 | ~8 it/s | ~52 min |
| Small (138M) | M2 Ultra | ~3 it/s | ~2.3 hours |
| Small (138M) | M1 Pro | ~1.5 it/s | ~4.6 hours |
| Medium (350M) | RTX 4090 | ~4 it/s | ~1.7 hours |
| Medium (350M) | M2 Ultra | ~1.2 it/s | ~5.8 hours |
| Large (760M) | RTX 4090 | ~2 it/s | ~3.5 hours |
| Large (760M) | A100 80GB | ~6 it/s | ~1.2 hours |

---

## Hardware-Specific Tuning

### CUDA GPU

**Optimal settings:**
```yaml
training:
  batch_size: 8                  # Adjust based on VRAM
  gradient_accumulation_steps: 4
  num_workers: 4                 # Parallel data loading
  bf16: true                     # BF16 on Ampere+ (RTX 3090/4090, A100)
  fp16: false                    # Use FP16 on V100/T4
```

**VRAM requirements (small model, batch=4, seq=512):**

| Precision | VRAM (training) | VRAM (inference) |
|-----------|----------------|-----------------|
| FP32 | ~2.1 GB | ~0.8 GB |
| BF16 | ~1.1 GB | ~0.4 GB |
| FP16 | ~1.1 GB | ~0.4 GB |

**Multi-GPU:** Not yet supported (no DDP/FSDP). Training on one GPU at a time.

### Apple Silicon (MPS)

**Optimal settings:**
```yaml
training:
  batch_size: 2                  # MPS memory is shared with system
  gradient_accumulation_steps: 64  # 2 × 64 = 128 effective batch
  num_workers: 0                 # CRITICAL: MPS + multiprocessing = hangs
  bf16: false                    # MPS doesn't support BF16
  fp16: false                    # MPS FP16 support is limited
```

**MPS performance notes:**
- The MPS backend is slower than CUDA but works correctly
- First few steps may be slow (~10s) due to compilation; subsequent steps are faster (~1–3s)
- `num_workers=0` is mandatory — MPS + multiprocessing causes hangs
- `pin_memory` is automatically disabled for MPS

**M1 vs M2 vs M3:**

| Chip | Memory Bandwidth | Expected Speed (138M) |
|------|-----------------|----------------------|
| M1 Pro | ~200 GB/s | ~1.5 it/s |
| M1 Max | ~400 GB/s | ~2.5 it/s |
| M2 Pro | ~200 GB/s | ~1.8 it/s |
| M2 Max | ~400 GB/s | ~3.0 it/s |
| M2 Ultra | ~800 GB/s | ~3.5 it/s |
| M3 Max | ~400 GB/s | ~3.5 it/s |

### CPU-Only

**Optimal settings:**
```yaml
training:
  batch_size: 1                  # CPU is much slower
  gradient_accumulation_steps: 128
  num_workers: 2
  bf16: false
  fp16: false
```

Training on CPU is feasible for the test config but impractical for full training (estimated 100+ hours for 138M). Use CPU only for:
- Smoke testing on machines without GPU
- Inference (much faster than training)
- Data preprocessing

---

## Troubleshooting Common Issues

### CUDA Out of Memory

```
RuntimeError: CUDA out of memory. Tried to allocate 512.00 MiB
```

**Immediate fixes:**
1. Reduce `batch_size` (halve until it fits)
2. Reduce `max_seq_length` (512 → 256)
3. Enable mixed precision (`bf16: true` or `fp16: true`)
4. Reduce `gradient_accumulation_steps` (not memory, but lets you use smaller batch)

**Calculate your VRAM budget:**
```
Model params (FP32): 138M × 4 bytes = 552 MB
Optimizer states: 138M × 8 bytes (Adam) = 1.1 GB
Activations: batch × seq × hidden × layers × precision
Total estimate: ~2.1 GB for small model at batch=4
```

### MPS Hangs

The training appears to freeze (no progress for >60 seconds).

**Causes & fixes:**
1. `num_workers > 0` → Set to 0
2. `pin_memory = True` → Set to False (already handled in code)
3. Very large batch → Reduce to 1–2
4. First step compilation → Wait 10–30 seconds (normal)

### Loss Not Decreasing

**Checklist:**
1. Is the data loaded correctly? Check `len(train_dataset)` > 0
2. Are the labels correct? Verify `labels != -100` for non-padding tokens
3. Is the LR reasonable? Try 3e-4 for small model
4. Is gradient clipping working? Check `grad_norm` in logs
5. Is the model in training mode? `model.train()` should be called

### Hub Upload Fails

```
Error uploading to HuggingFace Hub: Authentication failed
```

1. Ensure `HF_TOKEN` is set in `.env`:
   ```
   HF_TOKEN=hf_your_token_here
   ```
2. Verify the token has `write` permissions
3. Check that `hub_repo_id` exists on HuggingFace
4. Try `cleanup_after_upload: false` to keep local checkpoints

---

## See Also
- [Dataset Pipeline](DATASET_PIPELINE.md) — preparing data for training
- [Inference Guide](INFERENCE_GUIDE.md) — using trained models for generation
- [Expert Iteration](../EXPERT_ITERATION_READY.md) — self-improving training loop
- [Scaling Guide](../SCALING_GUIDE.md) — training larger model variants
- [Architecture Overview](../ARCHITECTURE.md) — model architecture reference