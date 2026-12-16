# About the Creator — Deep Reasoning LLM

> **Who built this, why, and the philosophy behind the project.**

---

## The Author

**Username:** ana01011 (GitHub: [ana01011](https://github.com/ana01011))  
**Email:** physicos88@gmail.com  
**Background:** Physics, Mathematics, Computer Science  
**Role:** Independent researcher and open-source developer

---

## Origin Story

### Day Zero — February 16, 2026

This project started from a simple question: *"Can I build a transformer that reasons, from scratch, without copying anyone's code?"*

The answer, after hundreds of hours of work, is this repository — a complete from-scratch implementation of a reasoning-focused language model.

### The Training Breakthrough

The first training runs were chaotic. Losses would spike, the tokenizer would misalign, and the model would collapse into repeating patterns. But through iterative debugging — fixing gradient clipping, tuning the LR schedule, and aligning special tokens — the model began to converge. A loss of 1.08 after 25k steps was the first real signal that the architecture worked.

### The Expert Iteration Phase

The real innovation came next: a self-improving training loop where the model generates its own training data, filters for quality, and retrains on the best outputs. This "expert iteration" approach — inspired by AlphaGo's self-play — lets the model bootstrap its own reasoning ability beyond what the initial dataset provides.

### The Documentation Phase

In December 2026, the project underwent a comprehensive documentation overhaul — transforming sparse notes into a full suite of professional documentation:

| What | Size | Covers |
|------|------|--------|
| **ARCHITECTURE.md** | 19 KB | Full architecture reference: GQA math, RoPE derivation, parameter budget |
| **QUICKSTART.md** | 9 KB | 10-minute walkthrough from clone to first generation |
| **EXPERT_ITERATION_READY.md** | 17 KB | Self-improvement loop with verification modes and quality metrics |
| **GQA_FLASH_ATTENTION_UPGRADE.md** | 10 KB | Upgrade report with before/after benchmarks |
| **SCALING_GUIDE.md** | 10 KB | 138M → 2.7B scaling presets |
| **OPEN_SOURCE.md** | 8 KB | Community guidelines, FAQ, licensing |
| **CHANGELOG.md** | 5 KB | Complete version history |
| **docs/DATASET_PIPELINE.md** | 15 KB | Data formats, loaders, performance tuning |
| **docs/TRAINING_GUIDE.md** | 21 KB | Full training lifecycle with hardware-specific configs |
| **docs/INFERENCE_GUIDE.md** | 15 KB | Generation, sampling, API serving |
| **docs/TOKENIZATION.md** | 14 KB | Unigram algorithm with mathematical formulation |
| **docs/CONTRIBUTING.md** | 11 KB | PR guidelines, architecture proposals, roadmap |

Every file is cross-linked — you can start anywhere and navigate the full documentation suite.

---

## The Philosophy

### Build from First Principles

Every line of code is written from scratch. No copying from existing implementations. This means:
- **Deep understanding** — every component is understood, not just imported
- **Full control** — nothing is hidden behind a library abstraction
- **Educational value** — the codebase serves as a complete transformer reference

### Architecture Over Tuning

A well-designed architecture beats endless hyperparameter tuning. The model uses:
- **GQA** — Efficient inference without sacrificing quality
- **RoPE** — Clean relative position encoding with extrapolation benefits
- **SwiGLU** — Gated activation proven superior to ReLU/GELU in modern LLMs
- **Pre-LayerNorm** — Stable training at scale
- **Flash Attention 2** — Memory-efficient exact attention

These are the same building blocks used by Llama 3, Mistral, and Gemma.

### Self-Improvement Over Static Data

The expert iteration loop is the project's core innovation — the model learns from its own best outputs, bootstrapping reasoning ability beyond the initial dataset. This is the path toward models that genuinely improve themselves.

### Community-Driven Evolution

> *"We all contribute to the architecture and make it one of the best. We train the model on our own datasets."*

This is not a project by a single person — it's an invitation. The architecture is open. Anyone can contribute improvements, train on their own data, and share their weights.

---

## Multi-Domain Foundation

The creator's background across Physics, Mathematics, and Computer Science directly shapes the project:

### Physics
- **Symmetry & conservation** → RoPE preserves relative position structure
- **Energy landscapes** → Loss landscape intuition for LR scheduling
- **Dynamical systems** → Training dynamics as a dynamical system

### Mathematics
- **Linear algebra** → Attention as softmax over pairwise similarity
- **Information theory** → Cross-entropy loss, KL divergence, token probability distributions
- **Optimization** → AdamW, cosine decay, gradient clipping

### Computer Science
- **Systems design** → Modular codebase with clean separation of concerns
- **Performance engineering** → Flash Attention, mixed precision, efficient data loading
- **Software engineering** → Type hints, docstrings, config-driven design

---

## Road Ahead

| Area | Plans |
|------|-------|
| **Distributed training** | FSDP, DeepSpeed, multi-node support |
| **Larger vocabulary** | 32K and 64K tokenizer variants |
| **Longer context** | 2K+ sequence length with ring attention |
| **Flash Attention 3** | FP8 support on Blackwell |
| **RLHF / DPO** | Preference-based alignment |
| **Eval suite** | Standardized benchmarks (GSM8K, MATH, HumanEval) |
| **Quantization** | INT8/INT4 for efficient deployment |
| **MoE variants** | Mixture-of-Experts layer experiments |
| **Web UI** | Gradio/Streamlit chat interface |

---

## Technical Identity

| Attribute | Value |
|-----------|-------|
| **Language** | Python 3.10+ |
| **Framework** | PyTorch 2.0+ |
| **Tokenization** | SentencePiece Unigram (16,384 vocab) |
| **Architecture** | GQA, RoPE, SwiGLU, Pre-LN, Flash Attention 2 |
| **Key innovation** | Expert Iteration self-improving training loop |
| **Scale** | 138M → 2.7B parameters, configurable via YAML |
| **Start date** | February 16, 2026 |
| **Current phase** | Documentation complete — ready for community contribution |

---

## See Also

- [ARCHITECTURE.md](ARCHITECTURE.md) — technical deep dive into the model
- [QUICKSTART.md](QUICKSTART.md) — get up and running in 10 minutes
- [CHANGELOG.md](CHANGELOG.md) — version history
- [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) — how to contribute

---

*Built from scratch. Trained from random weights. Open for collaboration.*

*— ana01011, December 2026*