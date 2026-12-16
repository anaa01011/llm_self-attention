# Quick Start Guide — Deep Reasoning LLM

> **Get up and running in 10 minutes.** Train a reasoning transformer from scratch on your own data.

---

## Table of Contents

- [Philosophy](#philosophy)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Step 1: Train a Tokenizer](#step-1-train-a-tokenizer)
- [Step 2: Prepare Data](#step-2-prepare-data)
- [Step 3: Smoke Test](#step-3-smoke-test)
- [Step 4: Train the Model](#step-4-train-the-model)
- [Step 5: Generate Text](#step-5-generate-text)
- [Full Example Workflow](#full-example-workflow)
- [Next Steps](#next-steps)

---

## Philosophy

This repository implements a **from-scratch, reasoning-focused transformer language model**. Key principles:

- **Community-driven architecture** — contribute improvements that benefit everyone
- **Train on your own data** — no reliance on pre-trained weights from closed models
- **Weight portability** — anyone can load and run weights trained by others
- **Open architecture** — built on GQA, RoPE, SwiGLU, Flash Attention 2 — the same building blocks as Llama 3, Mistral, and Gemma

---

## Prerequisites

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **GPU** | 4GB VRAM (GTX 1650) | 16GB+ VRAM (RTX 4090) |
| **Apple Silicon** | M1 with 8GB unified | M2/M3 with 16GB+ |
| **CPU-only** | 8 cores, 16GB RAM | 16 cores, 32GB RAM |
| **Disk** | 10GB free | 50GB+ for larger models |

### Software Requirements

- **Python 3.8–3.12**
- **PyTorch 2.0+** (install separately for CUDA/MPS)
- **CUDA Toolkit 11.8+** (for NVIDIA GPUs)

---

## Installation

### 1. Clone the repository

```bash
git clone <your-fork>
cd llm_self-attention
```

### 2. Set up a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
# or: venv\Scripts\activate  # Windows
```

### 3. Install dependencies

```bash
make install
```

Or manually:

```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install torch>=2.0.0   # If you need a specific CUDA version
```

### 4. (Optional) Install Flash Attention 2

For GPU training with Flash Attention 2:

```bash
pip install flash-attn --no-build-isolation
```

This is optional — the model falls back to manual attention automatically.

---

## Step 1: Train a Tokenizer

The model needs a SentencePiece tokenizer trained on your data. A pre-trained tokenizer is included at `tokenizer/tokenizer.model`, but for best results, train on your own corpus:

```bash
# Prepare raw text data
mkdir -p data/raw
# Put your .txt files in data/raw/

# Train the tokenizer
python scripts/train_tokenizer.py \
    --data_dir data/raw \
    --output_dir tokenizer \
    --vocab_size 16000
```

**What this creates:**
- `tokenizer/tokenizer.model` — SentencePiece model
- `tokenizer/tokenizer_config.json` — HuggingFace config
- `tokenizer/special_tokens_map.json` — Special token mappings

> **Note:** The default config uses `vocab_size: 16000`. If you train with a different vocab size, update `configs/base_config.yaml` to match.

---

## Step 2: Prepare Data

### Option A: Use the sample data (quick start)

The repository includes 150+ curated reasoning examples:

```bash
python scripts/prepare_sample_data.py
```

This creates:
- `data/train/train.jsonl` — Training data (100+ examples)
- `data/eval/eval.jsonl` — Evaluation data (50+ examples)

### Option B: Use your own data

Create JSONL files with reasoning examples:

```jsonl
{"question": "A rectangle has length 10 and width 5. What is its area?",
 "reasoning": "Area = length × width = 10 × 5 = 50 square units.",
 "answer": "50 square units"}

{"question": "Solve for x: 3x + 7 = 22",
 "reasoning": "Subtract 7 from both sides: 3x = 15. Divide both sides by 3: x = 5.",
 "answer": "x = 5"}
```

Place them in:
- `data/train/train.jsonl` (training)
- `data/eval/eval.jsonl` (evaluation)

### Option C: Plain text pretraining

For general language modelling, use `.txt` files:

```
# data/train/corpus.txt
This is the first document.
It can span multiple paragraphs.

This is the second document.
```

---

## Step 3: Smoke Test

Run a 30-second test to verify everything is wired correctly:

```bash
python scripts/train.py --config configs/test_config.yaml
```

**Expected output:**

```
[2026-12-16 12:00:00] Step      5/50 | Loss: 9.8723 | LR: 1.5e-04 | Speed: 3.2 it/s
[2026-12-16 12:00:02] Step     10/50 | Loss: 8.6541 | LR: 3.0e-04 | Speed: 3.1 it/s
...
[2026-12-16 12:00:12] Step     50/50 | Loss: 5.4321 | LR: 3.0e-04 | Speed: 3.3 it/s

═══════════════════════════════════════════════════════════════
Training completed!
Checkpoint saved to checkpoints/test-checkpoint-50
═══════════════════════════════════════════════════════════════
```

**If it fails:**
- `ModuleNotFoundError` → Run `make install` or `pip install -r requirements.txt`
- `CUDA out of memory` → Use `test_config.yaml` (it's already tuned for low memory)
- `MPS not available` → On Intel Mac, set `device: "cpu"` in the test config

---

## Step 4: Train the Model

### Base model (138M parameters)

```bash
python scripts/train.py --config configs/base_config.yaml
```

**Training progress:**

```
[2026-12-16 14:30:00] Step   1000/25000 | Loss: 4.8723 | LR: 2.8e-04 | Speed: 3.2 it/s
[2026-12-16 14:35:00] Step   2000/25000 | Loss: 3.6541 | LR: 3.0e-04 | Speed: 3.1 it/s
...
[2026-12-16 18:00:00] Step  25000/25000 | Loss: 2.1543 | LR: 3.0e-05 | Speed: 3.3 it/s
```

**Expected training time:**

| Device | Time (25k steps) | Speed |
|--------|------------------|-------|
| RTX 4090 | ~52 min | ~8 it/s |
| RTX 3090 | ~1.2 hours | ~6 it/s |
| M2 Ultra | ~2.3 hours | ~3 it/s |
| M1 Pro | ~4.6 hours | ~1.5 it/s |
| M1 (8GB) | ~6 hours | ~1 it/s |

### Configuring for your hardware

Adjust `configs/base_config.yaml` based on your device:

**High-end GPU (RTX 4090, 24GB VRAM):**
```yaml
training:
  batch_size: 16
  gradient_accumulation_steps: 2
  bf16: true
data:
  num_workers: 4
```

**Mid-range GPU (RTX 3060, 12GB VRAM):**
```yaml
training:
  batch_size: 4
  gradient_accumulation_steps: 8
  bf16: true
```

**Apple Silicon (M1, 8GB unified):**
```yaml
training:
  batch_size: 1
  gradient_accumulation_steps: 128
  bf16: false
data:
  num_workers: 0
```

### Scaling to larger models

Use the preset system:

```bash
# Medium (350M)
python scripts/train.py --preset medium

# Large (760M)
python scripts/train.py --preset large

# Custom config override
python scripts/train.py --preset xlarge --batch_size 1
```

---

## Step 5: Generate Text

### Interactive mode

```bash
python scripts/inference.py \
    --checkpoint checkpoints/checkpoint-25000 \
    --interactive \
    --temperature 0.7
```

### Single prompt

```bash
python scripts/inference.py \
    --checkpoint checkpoints/checkpoint-25000 \
    --prompt "What is the capital of France?" \
    --max_length 50
```

### With reasoning trigger

```bash
python scripts/inference.py \
    --checkpoint checkpoints/checkpoint-25000 \
    --prompt "Let's think step by step: If a train travels at 60 mph for 2.5 hours, how far does it go?" \
    --temperature 0.3
```

### Generating multiple responses

```bash
python scripts/inference.py \
    --checkpoint checkpoints/checkpoint-25000 \
    --prompt "Solve for x: 2x + 5 = 13" \
    --num_sequences 3 \
    --temperature 0.9
```

---

## Full Example Workflow

```bash
# 1. Install
git clone <your-fork> && cd llm_self-attention
make install

# 2. Prepare data
python scripts/prepare_sample_data.py

# 3. Smoke test
python scripts/train.py --config configs/test_config.yaml

# 4. Train (30 minutes on a good GPU)
python scripts/train.py --config configs/base_config.yaml

# 5. Chat with your model!
python scripts/inference.py \
    --checkpoint checkpoints/checkpoint-25000 \
    --interactive
```

**Total time:** ~35 minutes from clone to first generation.

---

## Next Steps

| Topic | Guide |
|-------|-------|
| **Architecture details** | [ARCHITECTURE.md](ARCHITECTURE.md) — GQA, RoPE, SwiGLU explained |
| **Data pipeline** | [docs/DATASET_PIPELINE.md](docs/DATASET_PIPELINE.md) — custom datasets |
| **Training guide** | [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) — monitoring, tuning, scaling |
| **Inference & generation** | [docs/INFERENCE_GUIDE.md](docs/INFERENCE_GUIDE.md) — sampling strategies, API serving |
| **Tokenization** | [docs/TOKENIZATION.md](docs/TOKENIZATION.md) — SentencePiece, special tokens |
| **Expert iteration** | [EXPERT_ITERATION_READY.md](EXPERT_ITERATION_READY.md) — self-improving training |
| **Scaling presets** | [SCALING_GUIDE.md](SCALING_GUIDE.md) — 138M → 2.7B |
| **Contributing** | [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) — how to contribute |
| **Changelog** | [CHANGELOG.md](CHANGELOG.md) — version history |

---

*Happy training! The architecture is open — contribute, train on your data, and share your weights.*