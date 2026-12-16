# 👤 About the Creator

> *The story behind this project — who built it, why, and the philosophy that drives it.*

---

## The Author

**GitHub:** [anaa01011](https://github.com/anaa01011)  
**Email:** physicos88@gmail.com  
**Background:** Physics, Mathematics, Computer Science — a multidisciplinary foundation that informs every architectural decision in this codebase.

This project is the work of a single developer who built a production-grade transformer language model **from scratch** — no copying pretrained weights, no fine-tuning existing checkpoints, no shortcuts.

---

## The Origin Story

### February 16, 2026 — Day Zero

The first commit (`7cc2b76`) was an **Initial commit** — the seed of what would become a complete reasoning-focused transformer. The author had a clear vision from the start: build a model that doesn't just memorise answers, but **learns to reason**.

### The Training Breakthrough

The second commit (`b63d55d`) already showed a training result that most hobbyist projects never achieve:

> *"First randomization batch training with moving average loss convergence to 1.08 with 25k step training of batch size 8 with 512 attention context window. The loss plateaus very good with some million token attendance and with cosine scheduler moving average loss plateaus 5.28…"*

The author was achieving **real loss convergence** — not just copying code and hoping it works, but actually training models, reading loss curves, and understanding what the numbers meant.

### The "Suicide Commit"

On **August 16, 2026**, the author made what they called a "suicide commit" (`ae24953`) — a major cleanup that came with a warning:

> *"Trust me you don't wanna mess with training pipeline unless you're expanding the number of parameters, number of hidden layers, and attention heads — so carefully go through all the docs before touching anything."*

This was the moment the project matured. The author had spent six months understanding every moving part deeply enough to know which components were fragile and which were robust.

### The Documentation Phase (December 16, 2026)

In a single day, the author transformed a bare-bones research repo into a **comprehensively documented open-source project**:

| Commit | What it did |
|--------|-------------|
| `b30485b` | Cleaned junk, added ARCHITECTURE.md, CHANGELOG.md, LICENSE, OPEN_SOURCE.md, SCALING_GUIDE.md |
| `ae670e5` | Added 5 deep-dive docs (training, inference, data, tokenization, contributing), rewrote 4 existing docs |

---

## The Philosophy

### 1. Build from First Principles

> *"We train the model on our own datasets rather than getting so-called open-source models with their pretrained weights."*

The author rejects the common pattern of downloading Llama/Mistral weights and fine-tuning. Every parameter in this model was **initialised randomly and trained from scratch**. This is rare — most "open-source LLM projects" are wrappers around pretrained weights.

### 2. Architecture Over Tuning

The model implements the exact architectural choices that power Llama 3, Mistral, Gemma, and Phi-3 — **GQA, RoPE, SwiGLU, Pre-LN, Flash Attention 2** — not because they're trendy, but because the author understood *why* each one works and implemented them from scratch in pure PyTorch.

### 3. Self-Improvement Over Static Data

The **Expert Iteration** training loop is the heart of the project. Instead of supervised fine-tuning on static (question, answer) pairs, the model generates multiple reasoning paths, filters for quality, and trains only on the good ones. This is the same principle behind AlphaGo's self-play and DeepSeek-R1 — and the author implemented it in a <200M parameter model on consumer hardware.

### 4. Community-Driven Evolution

> *"We all contribute to the architecture and make it one of the best."*

The project is designed from day one to accept contributions at the **architecture level** — new attention variants, activation functions, training strategies — not just dataset contributions.

---

## What This Project Represents

| Aspect | What it shows about the creator |
|--------|-------------------------------|
| **Architecture knowledge** | Understands every component at the mathematical level — not just API calls |
| **Training experience** | Has run real training runs, read real loss curves, tuned real hyperparameters |
| **Code craftsmanship** | Clean, modular PyTorch with HuggingFace-compatible interfaces |
| **Documentation skill** | Can explain complex transformer internals clearly for different audiences |
| **Open-source values** | Licensed for community use, designed for collaborative improvement |

---

## The Multi-Domain Foundation

The author's background spans three domains that converge in this project:

### 🔬 Physics
- Understanding of **dynamical systems** informs the training dynamics and loss landscape intuition
- **Symmetry and invariance** concepts map naturally to position encoding (RoPE) and attention structure

### 📐 Mathematics
- The **attention mechanism** is fundamentally linear algebra — the author's mathematical training shows in the clean derivations and precise notation
- **Probability and information theory** underpin the tokenization, sampling strategies, and loss functions

### 💻 Computer Science
- **Systems thinking** — the data pipeline, checkpointing, mixed precision, and distributed training considerations show production awareness
- **Software engineering** — clean abstractions, configuration-driven design, test configurations

---

## The Road Ahead

The author has laid out an ambitious roadmap:

- [ ] **Distributed training** — DeepSpeed Zero-2/3, FSDP for multi-GPU scaling
- [ ] **Larger vocabulary** — 32k and 128k tokenizer presets
- [ ] **Flash Attention 3** — Hopper GPU support
- [ ] **Continuous batching** — production inference server
- [ ] **Speculative decoding** — 2–3× faster generation
- [ ] **LoRA/QLoRA** — efficient fine-tuning adapters
- [ ] **RLHF pipeline** — reward modelling + PPO alignment
- [ ] **Evaluation suite** — MMLU, GSM8K, HumanEval benchmarks

These aren't vague wishes — they're the natural next steps for someone who has already proven they can build a modern transformer from nothing.

---

## In Their Own Words

From the README's Analysed by Omnius section:

> *"A solid, from-scratch research implementation that faithfully reproduces the architectural decisions behind 2024–2026 SOTA language models. The Expert Iteration training loop is the standout feature — it moves beyond simple supervised fine-tuning toward self-improving reasoning."*

**Best suited for:** researchers experimenting with reasoning training techniques, developers learning transformer internals through real training runs, and anyone who wants to train a capable small-to-medium model on their own data without relying on pretrained weights.

---

## Technical Identity Summary

| Detail | Value |
|--------|-------|
| **GitHub** | [anaa01011](https://github.com/anaa01011) |
| **Email** | physicos88@gmail.com |
| **Alternate handle** | Compunym (early commit) |
| **Domain** | Physics + Mathematics + Computer Science |
| **Project type** | From-scratch transformer LLM with reasoning |
| **Architecture** | GQA, RoPE, SwiGLU, Pre-LN, Flash Attention 2 |
| **Key innovation** | Expert Iteration self-improving training loop |
| **Scale** | 138M → 2.7B parameters, configurable via YAML |
| **Start date** | February 16, 2026 |
| **Current phase** | Comprehensive documentation + open-source release |

---

*Built from scratch. Trained from random weights. Open for collaboration.*

*— ana01011, December 2026*