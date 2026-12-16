# Deep Reasoning LLM

> A from-scratch transformer language model with Grouped Query Attention, Rotary Position Embeddings, SwiGLU activations, and a self-improving expert iteration training loop.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](OPEN_SOURCE.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)]()

---

## Quick Navigation

| If you want to... | Start here |
|-------------------|-----------|
| **Run the model** | [`QUICKSTART.md`](QUICKSTART.md) — 10-minute walkthrough |
| **Understand the architecture** | [`ARCHITECTURE.md`](ARCHITECTURE.md) — full transformer block reference |
| **Train from scratch** | [`docs/TRAINING_GUIDE.md`](docs/TRAINING_GUIDE.md) — training lifecycle, configs, hardware tuning |
| **Generate text** | [`docs/INFERENCE_GUIDE.md`](docs/INFERENCE_GUIDE.md) — interactive, batch, API |
| **Understand tokenization** | [`docs/TOKENIZATION.md`](docs/TOKENIZATION.md) — Unigram algorithm, vocab analysis |
| **Use self-improving training** | [`EXPERT_ITERATION_READY.md`](EXPERT_ITERATION_READY.md) — self-play loop |
| **Scale up** | [`SCALING_GUIDE.md`](SCALING_GUIDE.md) — 138M → 2.7B presets |
| **Contribute** | [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md) — PR guidelines, architecture proposals |
| **Learn the project's origin** | [`ABOUT_THE_CREATOR.md`](ABOUT_THE_CREATOR.md) — author background, philosophy |

---

## What This Is

A **from-scratch transformer language model** — not a wrapper around existing libraries. Every component is implemented directly in PyTorch:

- **Grouped Query Attention (GQA)** — 8 KV heads, 32 query heads for efficient inference
- **Rotary Position Embeddings (RoPE)** — relative position encoding with no learned parameters
- **SwiGLU Activation** — gated activation function for better convergence
- **Pre-LayerNorm** — stable training with RMSNorm
- **Flash Attention 2** — memory-efficient exact attention with KV caching
- **Unigram Tokenizer** — 16,384 vocabulary, sentencepiece-based

The model features a **self-improving training loop** (Expert Iteration) that interleaves generation, filtering, and retraining — the model learns from its own best outputs.

---

## Project Structure

```
llm_self-attention/
│
├── 📖 **Documentation** (root)
│   ├── [README.md](README.md)               ← You are here
│   ├── [ARCHITECTURE.md](ARCHITECTURE.md)   — Full architecture reference (19 KB)
│   ├── [QUICKSTART.md](QUICKSTART.md)       — 10-minute getting started (9 KB)
│   ├── [EXPERT_ITERATION_READY.md](EXPERT_ITERATION_READY.md) — Self-improvement loop (17 KB)
│   ├── [GQA_FLASH_ATTENTION_UPGRADE.md](GQA_FLASH_ATTENTION_UPGRADE.md) — Upgrade report (10 KB)
│   ├── [SCALING_GUIDE.md](SCALING_GUIDE.md) — 138M → 2.7B presets (10 KB)
│   ├── [OPEN_SOURCE.md](OPEN_SOURCE.md)     — Community & license (8 KB)
│   ├── [CHANGELOG.md](CHANGELOG.md)         — Version history (4 KB)
│   └── [ABOUT_THE_CREATOR.md](ABOUT_THE_CREATOR.md) — Project origin & author (8 KB)
│
├── 📖 **Documentation** (docs/)
│   ├── [DATASET_PIPELINE.md](docs/DATASET_PIPELINE.md)     — Data formats, loaders, tuning (15 KB)
│   ├── [TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)         — Full training lifecycle (21 KB)
│   ├── [INFERENCE_GUIDE.md](docs/INFERENCE_GUIDE.md)       — Generation, sampling, API (15 KB)
│   ├── [TOKENIZATION.md](docs/TOKENIZATION.md)             — Unigram algorithm, vocab (14 KB)
│   └── [CONTRIBUTING.md](docs/CONTRIBUTING.md)             — PR guidelines, roadmap (11 KB)
│
├── 🧠 **Source Code** (src/)
│   ├── model/              — Transformer blocks, GQA, RoPE, SwiGLU
│   ├── training/           — Trainer, ExpertIterationTrainer, loss functions
│   ├── data/               — ReasoningDataset, MixedDataset, tokenization
│   ├── inference/          — Generation loop, KV caching, sampling strategies
│   └── utils/              — Logging, checkpointing, configuration
│
├── ⚙️ **Configs** (configs/)
│   ├── base_config.yaml    — 138M default config
│   ├── test_config.yaml    — Smoke test config (tiny model)
│   └── *.yaml              — Scaling presets (350M, 760M, 1.3B, 2.7B)
│
├── 📜 **Scripts** (scripts/)
│   ├── train.py            — Training entry point
│   ├── generate.py         — Interactive/batch generation
│   ├── analyze_vocab.py    — Tokenizer vocabulary analysis
│   └── prepare_data.py     — Data preprocessing
│
├── 🔤 **Tokenizer** (tokenizer/)
│   ├── tokenizer.model     — SentencePiece Unigram model
│   └── tokenizer_config.json
│
├── 📊 **Data** (data/)
│   ├── train/              — Training datasets (JSONL/TXT)
│   └── eval/               — Evaluation datasets (JSONL/TXT)
│
└── 📁 **Checkpoints** (checkpoints/)
    └── checkpoint-*/       — Model weights, optimizer state, configs
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | PyTorch 2.0+ |
| Attention | GQA (Grouped Query Attention) + Flash Attention 2 |
| Position Encoding | Rotary Position Embeddings (RoPE) |
| Activation | SwiGLU (gated linear unit) |
| Normalization | Pre-LayerNorm (RMSNorm) |
| Tokenizer | SentencePiece Unigram (16,384 vocab) |
| Mixed Precision | BF16 (Ampere+), FP16 (Turing), FP32 fallback |
| Training | AdamW, Cosine Decay, Gradient Clipping |
| Logging | TensorBoard, WandB (optional) |
| Checkpointing | Local + HuggingFace Hub upload |
| Inference | Interactive, batch, chain-of-thought, Flask API |

---

## Key Specs

| Parameter | Value |
|-----------|-------|
| Vocabulary size | 16,384 |
| Hidden dimension | 768 |
| Layers | 12 |
| Attention heads | 32 (query) / 8 (KV) |
| Head dimension | 64 |
| Feed-forward hidden | 2,048 (SwiGLU: 2,048 × 2/3 → 2,048) |
| Max sequence length | 512 |
| Parameters | ~138M (base) |
| Supported sizes | 138M, 350M, 760M, 1.3B, 2.7B |

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full parameter breakdown and config reference.

---

## Recent Work

This project has undergone a **comprehensive documentation overhaul**:

| What | Details |
|------|---------|
| **14 markdown files** | Every aspect documented: architecture, training, inference, data, tokenization, scaling, contributing |
| **19.2 KB architecture guide** | Full transformer block flow, GQA math, RoPE derivation, parameter budget |
| **21 KB training guide** | Complete lifecycle with hardware-specific tuning for CUDA, MPS, and CPU |
| **5 new docs/ guides** | Dataset pipeline, training, inference, tokenization, contributing |
| **Self-improvement loop** | Expert iteration training documented with verification modes and quality metrics |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run smoke test (30 seconds)
python scripts/train.py --config configs/test_config.yaml

# 3. Generate text with pretrained model
python scripts/generate.py --prompt "Let's think step by step"

# 4. Full training (hours, GPU recommended)
python scripts/train.py --config configs/base_config.yaml
```

See [`QUICKSTART.md`](QUICKSTART.md) for the complete walkthrough.

---

## License

MIT — see [`OPEN_SOURCE.md`](OPEN_SOURCE.md) for details. Free for research, education, and commercial use.

---

*Created by **anaa01011** — see [`ABOUT_THE_CREATOR.md`](ABOUT_THE_CREATOR.md) for the project's origin story and philosophy.*