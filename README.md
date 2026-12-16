# 🧠 LLM Self-Attention — Deep Reasoning Transformer

> **A from-scratch, reasoning-focused transformer language model** — no pretrained weights, trained entirely on your own datasets. Implements the same architectural decisions behind Llama 3, Mistral, Gemma, and Phi-3.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture Deep Dive](#-architecture-deep-dive)
  - [Grouped-Query Attention (GQA)](#1-grouped-query-attention-gqa)
  - [Flash Attention 2](#2-flash-attention-2)
  - [Rotary Position Embeddings (RoPE)](#3-rotary-position-embeddings-rope)
  - [SwiGLU Activation](#4-swiglu-activation)
  - [Pre-LayerNorm](#5-pre-layernorm)
  - [Causal Masking](#6-causal-masking)
  - [The Full Transformer Block](#7-the-full-transformer-block)
- [Scaling Presets](#-scaling-presets) — [📏 Full Guide →](SCALING_GUIDE.md)
- [Expert Iteration Training](#-expert-iteration-training)
- [Training Pipeline](#-training-pipeline)
- [Inference & Generation](#-inference--generation)
- [Tokenization](#-tokenization)
- [Data Pipeline](#-data-pipeline)
- [Configuration Reference](#-configuration-reference)
- [Project Map](#-project-map)
- [Quick Start](#-quick-start)
- [Makefile Commands](#-makefile-commands)
- [Explainers & Visual Content](#-explainers--visual-content)
- [Performance & Memory](#-performance--memory)
- [Troubleshooting](#-troubleshooting)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [Analysed by Omnius](#-analysed-by-omnius)
- [Branches](#branches)

---

## Overview

This project implements a **modern transformer language model** from scratch in PyTorch, optimised for **chain-of-thought reasoning**. Unlike fine-tuning existing open-source models, this trains your own model from randomly initialised weights on your own data.

### Core Architecture (matches SOTA 2024–2026 models)

| Component | This Project | Llama 3 | Mistral | Phi-3 |
|-----------|-------------|---------|---------|-------|
| Attention | GQA (3:1) | GQA (8:1) | GQA (4:1) | MHA |
| Position | RoPE | RoPE | RoPE | RoPE |
| Activation | SwiGLU | SwiGLU | SwiGLU | SwiGLU |
| Norm | Pre-LN | Pre-LN (RMS) | Pre-LN (RMS) | Pre-LN |
| Flash Attn | ✅ Flash Attn 2 | ✅ | ✅ | ✅ |

### Standout Feature: Expert Iteration

The model doesn't just memorise answers. It **generates multiple reasoning paths per question, filters for quality, and trains only on the good ones** — a self-improving loop inspired by AlphaGo's self-play and DeepSeek-R1.

---

## 🏗 Architecture Deep Dive

### 1. Grouped-Query Attention (GQA)

**File:** `src/model/model.py` → `GroupedQueryAttention`

Standard multi-head attention (MHA) uses separate Key (K) and Value (V) projections for every Query (Q) head. This means KV cache size = `2 × num_heads × seq_len × d_head`, which grows linearly with the number of heads and becomes prohibitive at long contexts.

**GQA solves this** by sharing K and V projections across groups of Q heads. This implementation uses a **3:1 ratio** (12 Q-heads, 4 KV-heads) — the same ratio as Llama 3 8B.

```
MHA:   Q₀ Q₁ Q₂ Q₃ ... Q₁₁ → K₀ K₁ K₂ K₃ ... K₁₁   (12 KV heads)
GQA:   Q₀ Q₁ Q₂ | Q₃ Q₄ Q₅ | Q₆ Q₇ Q₈ | Q₉ Q₁₀ Q₁₁   (4 KV heads, each shared by 3 Q heads)
       K₀         K₁         K₂         K₃
```

**Mathematical formulation:**

For each group $g$ with $r$ query heads sharing key/value head $g$:

$$
\begin{aligned}
\text{head}_i &= \text{softmax}\left(\frac{Q_i K_g^{\mathsf{T}}}{\sqrt{d_k}}\right) V_g, \quad i \in \text{group } g \\
\text{GQA}(X) &= \text{Concat}(\text{head}_0, \ldots, \text{head}_{h-1}) W_O
\end{aligned}
$$

where $h = 12$ query heads, $g = 4$ KV heads, and $r = 3$ queries per KV head.

**Benefit:** ~3× smaller KV cache than full MHA, enabling longer generation on consumer hardware without quality loss.

**Code snippet:**

```python
def forward(self, hidden_states, attention_mask=None, past_key_value=None, use_cache=False):
    batch_size, seq_len, _ = hidden_states.shape
    
    # Project to Q, K, V
    query_states = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
    key_states = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
    value_states = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
    
    # Apply RoPE
    query_states, key_states = self.rotary(query_states, key_states, past_key_value)
    
    # Repeat KV heads to match Q heads (GQA expand)
    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)
    
    # Flash Attention 2 via PyTorch SDP
    attn_output = F.scaled_dot_product_attention(
        query_states, key_states, value_states,
        attn_mask=attention_mask,
        is_causal=False,
        dropout_p=self.attention_probs_dropout_prob if self.training else 0.0
    )
```

### 2. Flash Attention 2

**File:** `src/model/model.py` → `GroupedQueryAttention.forward` (via `F.scaled_dot_product_attention`)

Instead of materialising the full $n \times n$ attention matrix ($O(n^2)$ memory), Flash Attention 2 computes attention in **tiled blocks** that fit in fast on-chip SRAM, never writing the full matrix to GPU memory.

**Memory comparison** (for 512-token sequence, 768 hidden, 12 heads):

| Approach | Memory for attention scores |
|----------|---------------------------|
| Naive $QK^T$ | $512^2 \times 12 \times 2 = 6.3\text{ MB}$ (FP16) |
| Flash Attention 2 | $O(n)$ — ~100 KB per block |

This implementation uses **PyTorch's built-in `scaled_dot_product_attention`** — no `flash-attn` library dependency. It automatically selects the optimal kernel (Flash Attention on CUDA, efficient attention on CPU/MPS).

### 3. Rotary Position Embeddings (RoPE)

**File:** `src/model/model.py` → `RotaryPositionalEmbedding`

RoPE encodes position by **rotating** query and key vectors by an angle proportional to their position. Unlike learned positional embeddings, RoPE has no hard position limit and naturally decays attention weights between distant tokens.

**Mathematical formulation:**

For position $p$ and dimension pair $(2k, 2k+1)$:

$$
\theta_k = 10000^{-2k/d}
$$

$$
\begin{pmatrix}
q_{p,2k} \\
q_{p,2k+1}
\end{pmatrix}
\leftarrow
\begin{pmatrix}
\cos(p\theta_k) & -\sin(p\theta_k) \\
\sin(p\theta_k) & \cos(p\theta_k)
\end{pmatrix}
\begin{pmatrix}
q_{p,2k} \\
q_{p,2k+1}
\end{pmatrix}
$$

**Key property:** The dot product $Q_p K_t^\mathsf{T}$ depends only on the relative position $(p - t)$, not absolute positions. This means the model naturally generalises to longer sequences than it was trained on.

**Code snippet:**

```python
class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
    
    def forward(self, q, k, past_key_value=None):
        # Compute cos/sin for positions
        cos, sin = self._compute_cos_sin(q, past_key_value)
        # Apply rotation
        q = (q * cos) + (self._rotate_half(q) * sin)
        k = (k * cos) + (self._rotate_half(k) * sin)
        return q, k
```

### 4. SwiGLU Activation

**File:** `src/model/model.py` → `SwiGLUFFN`

The standard ReLU FFN: $\text{FFN}(x) = W_2 \cdot \text{ReLU}(W_1 x + b_1)$

SwiGLU replaces ReLU with a **gated SiLU**:

$$
\text{SwiGLU}(x) = (W_2 \cdot (\text{SiLU}(W_g x) \odot W_1 x))
$$

where $\text{SiLU}(x) = x \cdot \sigma(x)$ and $\odot$ is element-wise multiplication.

**Why it's better:** The gating mechanism gives the network finer control over information flow through the FFN. SwiGLU consistently outperforms ReLU and GELU in language modelling across model sizes, and has been the default in every major model since Llama (2023).

**Code snippet:**

```python
class SwiGLUFFN(nn.Module):
    def forward(self, x):
        # Gated linear unit with SiLU activation
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
    # Note: w1 = gate, w3 = up, w2 = down — 3 weight matrices instead of 2
```

This requires 3 weight matrices instead of 2, so the intermediate size is typically $\frac{8}{3}d$ to match parameter count.

### 5. Pre-LayerNorm

**File:** `src/model/model.py` → `TransformerBlock`

LayerNorm applied **before** each sublayer (attention and FFN), rather than after:

```
Post-LN (original Transformer):  x → Attn → LN → FFN → LN → x'
Pre-LN (this model):              x → LN → Attn → + → LN → FFN → + → x'
```

**Why:** Pre-LN prevents gradient explosion in deep models. With Post-LN, the gradient flows through the residual stream un-normalised, causing instability beyond ~6 layers. Pre-LN keeps gradients well-conditioned at any depth.

### 6. Causal Masking

**File:** `src/model/model.py` → `GroupedQueryAttention.forward`

A causal mask ensures token $i$ can only attend to tokens $j \leq i$:

$$
M_{ij} = \begin{cases}
0 & \text{if } j \leq i \\
-\infty & \text{if } j > i
\end{cases}
$$

Implemented as an **upper-triangular boolean mask** passed to `scaled_dot_product_attention`.

### 7. The Full Transformer Block

Each layer combines the above components in a standard Pre-LN residual configuration:

```mermaid
flowchart TD
    X[Input x] --> LN1[LayerNorm]
    LN1 --> GQA[GQA + RoPE + Flash Attn 2]
    GQA --> ADD1[(+ x)]
    ADD1 --> LN2[LayerNorm]
    LN2 --> FFN[SwiGLU FFN]
    FFN --> ADD2[(+)]
    ADD2 --> OUT[Output x']
```

**Code:** `src/model/model.py` → `TransformerBlock`

---

## 📊 Scaling Presets

**File:** `configs/scaling_presets.yaml`

The architecture scales through a single configuration system — change one YAML file, get a different-sized model:

| Preset | Hidden | Layers | Q Heads | KV Heads | Intermediate | Params | VRAM (FP32) | VRAM (BF16) |
|--------|--------|--------|---------|----------|-------------|-------|-------------|-------------|
| **Small** | 768 | 12 | 12 | 4 | 3072 | **138M** | ~2.1 GB | ~1.1 GB |
| **Medium** | 1024 | 24 | 16 | 5 | 4096 | **~350M** | ~4.0 GB | ~2.0 GB |
| **Large** | 1536 | 24 | 16 | 5 | 6144 | **~760M** | ~7.5 GB | ~3.8 GB |
| **XLarge** | 2048 | 24 | 32 | 10 | 8192 | **~1.3B** | ~12 GB | ~6 GB |
| **XXLarge** | 2560 | 32 | 32 | 10 | 10240 | **~2.7B** | ~22 GB | ~11 GB |

> **VRAM estimates:** training with batch_size=4, seq_len=512. Inference requires ~60% less. Use `--config configs/scaling_presets.yaml --preset medium` to select a preset.
> **📏 Detailed guide with VRAM breakdowns, training adjustments, custom presets, and performance expectations → [`SCALING_GUIDE.md`](SCALING_GUIDE.md)**

---

## 🔬 Expert Iteration Training

**Files:** `src/training/trainer.py` (core), `EXPERT_ITERATION_READY.md` (guide), `configs/base_config.yaml` (config)

### The Problem

Standard supervised fine-tuning trains on static (question, answer) pairs. The model learns to **imitate**, not to **reason**. It never practices generating its own solution paths.

### The Solution — Expert Iteration

The model generates **6 reasoning paths per question**, evaluates them, and trains only on the **top 3** (50% filter). The evaluation changes over training:

```
Step 0                                                 Step 100
├───────────────────────────┬──────────────────────────────────┤
      Phase 1: Dataset Mode           Phase 2: Automatic Mode
      Compare vs reference            Self-verify correctness
      Threshold: 0.4 similarity       Keep creative correct paths
```

### Phase 1 — Dataset Comparison (Steps 0–100)

```python
# From trainer.py — expert iteration logic
if step < self.config.training.expert_iteration.phase_switch_step:
    # Phase 1: Compare generated reasoning to reference answer
    similarity = compute_word_overlap(generated_text, reference_answer)
    if similarity >= self.config.training.expert_iteration.similarity_threshold:
        keep_for_training.append((generated_text, reference_answer))
```

- Generates 6 reasoning paths per training question
- Each path is compared to the dataset's reference answer using **word-overlap similarity** (Jaccard-like)
- Threshold: **0.4** (40% token overlap)
- Trains the model to **match the format and structure** of correct reasoning

### Phase 2 — Automatic Mode (Steps 100+)

```python
else:
    # Phase 2: Self-verification — no reference needed
    if self._verify_reasoning(generated_text):
        keep_for_training.append((generated_text, None))
```

- Still generates 6 paths, keeps top 3
- No reference answer — evaluates on **internal coherence and conclusion correctness**
- Encourages **novel reasoning paths** that arrive at the right answer differently from the dataset
- The model learns to discover solutions, not memorise them

### Why This Works

This mirrors how humans learn complex reasoning — you attempt a problem, check your work, and reinforce strategies that work. It's the same principle behind:

- **AlphaGo's self-play** — playing against itself improves faster than playing against fixed datasets
- **DeepSeek-R1** — reinforcement learning from self-generated reasoning traces
- **STaR (Self-Taught Reasoner)** — bootstrap reasoning by filtering self-generated chains-of-thought

### Configuration

From `configs/base_config.yaml`:

```yaml
training:
  expert_iteration:
    enabled: true
    num_samples: 6              # Paths generated per question
    keep_top_k: 3               # Paths kept for training
    similarity_threshold: 0.4   # Word-overlap threshold (Phase 1)
    phase_switch_step: 100      # Phase 1 → Phase 2 transition
    mode: "auto"                # Initial mode (auto = Phase 1 first)
```

---

## 🚂 Training Pipeline

**File:** `src/training/trainer.py` → `Trainer`

### Features

| Feature | Implementation |
|---------|---------------|
| **Mixed precision** | `torch.amp` — BF16 on CUDA, FP32 on MPS (automatic) |
| **Gradient accumulation** | Effective batch = per-device batch × `gradient_accumulation_steps` |
| **LR schedule** | Cosine decay with `warmup_steps` (default: 2000) |
| **Optimizer** | AdamW (`betas=(0.9, 0.95)`, `eps=1e-8`) |
| **Weight decay** | Applied to all non-bias, non-norm parameters |
| **Gradient clipping** | Max norm: 1.0 |
| **Logging** | TensorBoard (`runs/`), terminal progress bar |
| **Evaluation** | Performed every `eval_steps` on held-out data |
| **Checkpointing** | Automatic, keeps last 2 checkpoints |
| **Hub upload** | Optional HuggingFace Hub upload (set `HF_TOKEN` in `.env`) |
| **Resume training** | Auto-resumes from latest checkpoint |

### Configuration

From `configs/base_config.yaml`:

```yaml
training:
  batch_size: 8
  gradient_accumulation_steps: 4   # Effective batch = 32
  learning_rate: 3e-4
  warmup_steps: 2000
  max_steps: 100000
  weight_decay: 0.1
  max_grad_norm: 1.0
  eval_steps: 500
  save_steps: 1000
  logging_steps: 10
  output_dir: "checkpoints"
```

### Loss Curve (expected)

```
│ Loss
│
│ 7.0 ┤ ╲
│ 6.0 ┤  ╲
│ 5.0 ┤   ╲
│ 4.0 ┤    ╲╱╲
│ 3.0 ┤      ╲╱╲
│ 2.0 ┤        ╲╱────────── plateau
│
└────────────────────────── Steps
   0    20k    40k    60k    80k   100k
```

Expect rapid initial loss drop (first 10k steps), then gradual improvement. With Expert Iteration enabled, loss may show small spikes at phase-switch (step 100 in test mode, ~5k–10k in full training) as the model adapts to self-generated data.

---

## 🎯 Inference & Generation

**File:** `scripts/inference.py`

### Interactive Mode

```bash
python scripts/inference.py --checkpoint checkpoints/checkpoint-25000
```

Starts an interactive REPL where you type prompts and the model generates continuations.

### Batch Generation

```bash
python scripts/inference.py \
    --checkpoint checkpoints/checkpoint-25000 \
    --prompt "Solve: 2+2=" \
    --max_length 200 \
    --temperature 0.7 \
    --top_k 50 \
    --top_p 0.9 \
    --num_return_sequences 3
```

### Generation Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `temperature` | 0.7 | Sampling temperature (0 = greedy, higher = more random) |
| `top_k` | 50 | Keep only top K logits before sampling |
| `top_p` | 0.9 | Nucleus sampling — keep tokens with cumulative probability p |
| `max_length` | 200 | Max tokens to generate (excluding prompt) |
| `num_return_sequences` | 1 | Number of independent generations to return |
| `repetition_penalty` | 1.1 | Penalise repeated tokens (>1 reduces repetition) |
| `do_sample` | True | If False, always takes most likely token (greedy) |

### Sampling Strategy Guide

| Setting | Use Case |
|---------|----------|
| `temperature=0.0, do_sample=False` | Deterministic, factual answers |
| `temperature=0.7, top_p=0.9` | Creative but coherent (default) |
| `temperature=1.2, top_k=40` | Highly creative, diverse outputs |
| `temperature=0.3, top_k=10` | Focused, low-risk generation |

---

## 🔤 Tokenization

**Files:** `src/tokenizer/tokenizer.py`, `src/tokenizer/trainer.py`, `scripts/train_tokenizer.py`

### Algorithm: SentencePiece Unigram

The tokenizer uses **Unigram language model** — it finds the optimal subword segmentation by maximising the probability of the training data under a unigram model over subwords.

**Why Unigram over BPE:**
- Handles arbitrary text without pre-tokenisation (no whitespace splitting)
- Produces more linguistically meaningful subwords for languages without clear word boundaries
- Better handling of rare tokens via byte-fallback

### Special Tokens

| Token | ID | Purpose |
|-------|----|---------|
| `<pad>` | 0 | Padding for batch sequences |
| `<unk>` | 1 | Unknown character fallback |
| `<s>` | 2 | Beginning of sequence |
| `</s>` | 3 | End of sequence |
| ` thinking` | 4 | Begin reasoning chain |
| ` response` | 5 | End reasoning chain / begin answer |
| `<step>` | 6 | Reasoning step marker |
| `<conclusion>` | 7 | Final answer marker |

### Training Your Own Tokenizer

```bash
# Prepare raw text files in data/raw/
python scripts/train_tokenizer.py \
    --data_dir data/raw \
    --output_dir tokenizer \
    --vocab_size 16000
```

The tokenizer is then saved as `tokenizer/tokenizer.model` and loaded by the training script.

### Format Example

For a reasoning dataset entry, the tokenizer expects this format:

```
<s>If a train travels at 60 mph for 2.5 hours, how far does it travel?
 thinkingTo find distance, use formula: distance = speed × time.
60 mph × 2.5 hours = 150 miles.
 response
<conclusion>The train travels 150 miles.</s>
```

---

## 📂 Data Pipeline

**Files:** `src/data/dataset.py`, `scripts/prepare_sample_data.py`

### Supported Formats

| Format | Extension | Description |
|--------|-----------|-------------|
| **JSONL** | `.jsonl` | One JSON object per line — supports `question`, `reasoning`, `answer` fields |
| **Plain text** | `.txt` | Raw text, split on double newlines |
| **HuggingFace** | `hf:` prefix | Load from HuggingFace datasets hub |

### JSONL Format

```jsonl
{"question": "If a train travels at 60 mph for 2.5 hours, how far does it travel?", "reasoning": "To find distance, I need to use the formula: distance = speed × time. The speed is 60 mph and time is 2.5 hours. So distance = 60 × 2.5 = 150 miles.", "answer": "The train travels 150 miles."}
{"question": "A baker makes 24 cookies and wants to divide them equally among 6 people. How many cookies does each person get?", "reasoning": "To divide 24 cookies equally among 6 people, I need to perform division: 24 ÷ 6 = 4. Each person gets 4 cookies.", "answer": "Each person gets 4 cookies."}
```

### Generating Sample Data

```bash
python scripts/prepare_sample_data.py
```

Generates 150+ curated reasoning examples (math, logic, code) in `data/train/train.jsonl` and `data/eval/eval.jsonl`.

### Mixed Dataset Support

The `MixedDataset` class lets you combine multiple data sources with different sampling weights:

```python
dataset = MixedDataset(
    datasets=[reasoning_data, code_data, general_text],
    weights=[0.5, 0.3, 0.2],
    size=100000
)
```

---

## ⚙ Configuration Reference

**Files:** `configs/base_config.yaml`, `configs/scaling_presets.yaml`, `configs/test_config.yaml`

### Full Base Configuration

```yaml
model:
  # Architecture
  hidden_size: 768
  num_hidden_layers: 12
  num_attention_heads: 12
  num_key_value_heads: 4          # GQA: 3:1 ratio
  intermediate_size: 3072          # FFN hidden dim (4x hidden_size for SwiGLU)
  vocab_size: 16000
  max_position_embeddings: 512

  # Regularization
  hidden_dropout_prob: 0.1
  attention_probs_dropout_prob: 0.1
  layer_norm_eps: 1.0e-12

  # Activation & initialization
  hidden_act: "swiglu"
  initializer_range: 0.02

training:
  batch_size: 8
  gradient_accumulation_steps: 4
  learning_rate: 3.0e-4
  warmup_steps: 2000
  max_steps: 100000
  weight_decay: 0.1
  max_grad_norm: 1.0
  eval_steps: 500
  save_steps: 1000
  logging_steps: 10
  output_dir: "checkpoints"

  # Expert Iteration
  expert_iteration:
    enabled: true
    num_samples: 6
    keep_top_k: 3
    similarity_threshold: 0.4
    phase_switch_step: 100
    mode: "auto"

data:
  train_path: "data/train"
  eval_path: "data/eval"
  max_seq_length: 512
  data_type: "jsonl"

tokenizer:
  path: "tokenizer/tokenizer.model"
  vocab_size: 16000
```

### Test Configuration

`configs/test_config.yaml` overrides for quick smoke tests:

```yaml
# Overrides base config for testing
training:
  max_steps: 50
  batch_size: 2
  gradient_accumulation_steps: 1
  logging_steps: 5
  expert_iteration:
    enabled: false

model:
  hidden_size: 128
  num_hidden_layers: 2
  num_attention_heads: 4
  num_key_value_heads: 2
  intermediate_size: 512
  vocab_size: 1000
  max_position_embeddings: 64
```

---

## 🗂 Project Map

```
llm_self-attention/
│
├── configs/
│   ├── base_config.yaml          # Default training config (138M model)
│   ├── scaling_presets.yaml      # Medium → XXLarge presets
│   └── test_config.yaml          # Quick smoke test config
│
├── src/
│   ├── model/
│   │   ├── __init__.py
│   │   ├── config.py             # ReasoningLLMConfig (HF-compatible)
│   │   └── model.py              # Full model: GQA, RoPE, SwiGLU, TransformerBlock, LM head
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # Trainer: AMP, grad accum, cosine LR, eval, Hub upload
│   │
│   ├── tokenizer/
│   │   ├── __init__.py
│   │   ├── tokenizer.py          # ReasoningLLMTokenizer (HF-compatible SentencePiece wrapper)
│   │   └── trainer.py            # SentencePiece Unigram trainer
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # ReasoningDataset, MixedDataset, DataLoader factory
│   │
│   └── utils/
│       ├── __init__.py
│       └── helpers.py            # Seed, config load/save, param counting, FLOP estimator
│
├── scripts/
│   ├── train.py                  # Main training entry point
│   ├── inference.py              # Interactive and batch generation
│   ├── train_tokenizer.py        # Train SentencePiece on custom data
│   ├── prepare_sample_data.py    # Generate 150+ curated reasoning examples
│   └── cleanup_checkpoints.py    # Disk space management
│
├── data/
│   ├── train/                    # Training data (JSONL)
│   └── eval/                     # Evaluation data (JSONL)
│
├── docs/
│   ├── QUICKSTART.md             # Step-by-step setup guide
│   ├── EXPERT_ITERATION_READY.md # Expert iteration deep dive
│   └── GQA_FLASH_ATTENTION_UPGRADE.md  # MHA → GQA migration walkthrough
│
├── Makefile                      # Convenience commands
├── requirements.txt              # Python dependencies
└── .env                          # Optional: HF_TOKEN, WANDB_API_KEY
```

---

## ⚡ Quick Start

### Prerequisites

- Python 3.8+
- CUDA GPU (recommended: 16GB+ VRAM for base model)
- Or Apple Silicon (MPS) for smaller presets

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Generate Sample Data

```bash
python scripts/prepare_sample_data.py
```

### 3. Train Tokenizer

```bash
python scripts/train_tokenizer.py --data_dir data/raw --vocab_size 16000
```

### 4. Quick Test (30 seconds)

```bash
python scripts/train.py --config configs/test_config.yaml
```

### 5. Full Training

```bash
python scripts/train.py --config configs/base_config.yaml --tokenizer_path tokenizer/tokenizer.model
```

### 6. Generate

```bash
python scripts/inference.py --checkpoint checkpoints/checkpoint-25000 --prompt "Let's think step by step:"
```

---

## 🛠 Makefile Commands

| Command | Action |
|---------|--------|
| `make install` | Install dependencies |
| `make test` | Run test configuration (30s smoke test) |
| `make data` | Generate sample reasoning data |
| `make tokenizer` | Train SentencePiece tokenizer |
| `make train` | Start full training |
| `make inference` | Run interactive inference |
| `make clean` | Remove generated files and checkpoints |

---

## 🎬 Explainers & Visual Content

We created animated explainer videos that visualise the core concepts in this repo:

| Video | Duration | Description | Link |
|-------|----------|-------------|------|
| **How LLMs Work — 60s Explainer** | 60 sec | Full walkthrough: tokenisation → embedding → attention → generation | [📹 Watch](https://files.dunemachines.com/userfiles/395/generated/how_llms_work_60s.mp4) |
| **How LLMs Work — Short Cut** | 35 sec | Condensed version covering the attention mechanism | [📹 Watch](https://files.dunemachines.com/userfiles/395/generated/how_llms_work.mp4) |

A visual explainer post was also created for social distribution, covering the architecture specs and the Expert Iteration training loop.

---

## ⚡ Performance & Memory

### Parameter Counts by Component (138M Small model)

| Component | Parameters | % of Total |
|-----------|-----------|------------|
| Token embeddings | 768 × 16000 = **12.3M** | 8.9% |
| Per transformer layer (×12) | ~10.1M | 87.7% |
| - Attention (QKV + output) | 768 × (768 × 3 + 768) × 1 = **2.36M** | — |
| - SwiGLU FFN (3 matrices) | 768 × (3072 × 2 + 768) × 1 = **5.31M** | — |
| - LayerNorm (×2) | 768 × 2 = **1.5K** | — |
| LM head (tied with embeddings) | 0 (weight-tied) | 0% |
| Final LayerNorm | 768 | <0.01% |
| **Total** | **~138M** | **100%** |

### Memory Requirements

| Operation | Small (138M) | Medium (350M) | Large (760M) |
|-----------|-------------|---------------|--------------|
| **Training** (batch=4, seq=512) | ~2.1 GB | ~4.0 GB | ~7.5 GB |
| **Inference** (batch=1, seq=512) | ~0.8 GB | ~1.5 GB | ~2.8 GB |
| **KV cache per token** | ~24 KB | ~40 KB | ~40 KB |

### FLOP Estimate

```python
# From src/utils/helpers.py
flops = calculate_flops_per_token(
    num_layers=12, hidden_size=768,
    num_heads=12, vocab_size=16000, seq_length=512
)
# ~4.2 GFLOPS per token, ~2.1 TFLOPS per 512-token sequence
```

---

## 🔧 Troubleshooting

| Problem | Likely Cause | Solution |
|---------|-------------|----------|
| `CUDA out of memory` | Batch size too large for GPU | Reduce `batch_size` or `gradient_accumulation_steps` in config |
| `Tokenizer not found` | Tokenizer not trained yet | Run `make tokenizer` or `python scripts/train_tokenizer.py` |
| `No module named 'src'` | Wrong working directory | Run scripts from repo root (`cd llm_self-attention`) |
| Training loss is NaN | Learning rate too high | Reduce `learning_rate` to 1e-4 or enable gradient clipping |
| Slow training on MPS | MPS backend has limited optimisation | Use `batch_size=2`, `gradient_accumulation_steps=8` |
| Expert iteration not improving | Phase switch too early/late | Adjust `phase_switch_step` and `similarity_threshold` per dataset |
| `HF_TOKEN` not found | Hub upload failing | Create `.env` file with `HF_TOKEN=your_token_here` |
| Repetitive generation | Temperature too low | Increase `temperature` to 0.8–1.0 or enable `repetition_penalty` |

---

## 🗺 Roadmap

- [ ] **Distributed training** — DeepSpeed Zero-2/3, FSDP for multi-GPU
- [ ] **Larger vocabulary** — 32k and 128k tokeniser presets
- [ ] **Flash Attention 3** — Hopper GPU support when PyTorch integrates it
- [ ] **Continuous batching** — production inference server
- [ ] **Speculative decoding** — 2–3× faster generation
- [ ] **LoRA/QLoRA** — efficient fine-tuning adapters
- [ ] **RLHF pipeline** — reward modelling + PPO alignment
- [ ] **Evaluation suite** — MMLU, GSM8K, HumanEval benchmarks
- [ ] **Web UI** — Gradio/Streamlit inference interface

---

## 🤝 Contributing

We welcome contributions! The philosophy is simple:

> *"We all contribute to the architecture and make it one of the best. We train the model on our own datasets rather than getting so-called open-source models with their pretrained weights."*

### Areas to contribute

- **Architecture improvements** — new attention variants, activation functions, normalisation
- **Training enhancements** — better LR schedules, distributed strategies, data augmentation
- **Data pipelines** — more dataset formats, web data scrapers, quality filters
- **Evaluation** — standard benchmarks, reasoning metrics, test suites
- **Documentation** — tutorials, architecture diagrams, training guides
- **Inference optimisation** — KV cache quantisation, PagedAttention, speculative decoding

---

## 📚 Educational Path

This repo is also designed as a **learning resource** for understanding modern transformer architectures:

1. **Start with `config.py`** — understand the configuration system and hyperparameters
2. **Read `RotaryPositionalEmbedding`** — position encoding without learned embeddings
3. **Read `GroupedQueryAttention`** — the core attention mechanism with GQA
4. **Read `SwiGLUFFN`** — the gated feed-forward network
5. **Read `TransformerBlock`** — how all components compose into one layer
6. **Read `ReasoningLLMForCausalLM`** — the full model with LM head and generation
7. **Read `trainer.py`** — the training loop with Expert Iteration
8. **Read `dataset.py`** — data loading and format handling
9. **Read `tokenizer.py`** — the SentencePiece wrapper

Each file is self-contained and well-commented, making it easy to experiment with modifications.

---

## 👁 Analysed by Omnius

### Architecture Assessment

The model faithfully reproduces the **modern SOTA transformer recipe** used by Llama 3, Mistral, Gemma, and Phi-3 — but built entirely from scratch in PyTorch, with zero dependency on the `flash-attn` library.

| Decision | Implementation | Why it matters |
|----------|---------------|----------------|
| **GQA (3:1)** | 12 Q-heads, 4 KV-heads | 3× smaller KV cache vs MHA — critical for long-context inference on consumer hardware |
| **Flash Attention 2** | `torch.sdp` built-in | O(n) memory, works on CPU/CUDA/MPS with no extra install |
| **RoPE** | Rotary encoding on Q/K | No position limit, natural relative attention decay, extrapolates beyond training length |
| **SwiGLU** | Gated SiLU | Consistently outperforms ReLU/GELU; standard in all 2024+ models |
| **Pre-LayerNorm** | LN before sublayers | Stable training at any depth — the default for models >6 layers |
| **Causal masking** | Upper-triangular mask | Standard autoregressive left-to-right generation |

### Expert Iteration — Key Innovation

This is what distinguishes the project from a standard transformer implementation. Most open-source LLMs are trained on static datasets with supervised learning. Expert Iteration lets the model **explore the solution space and reinforce its own successful strategies** — the same principle behind AlphaGo's self-play and DeepSeek-R1's reinforcement learning.

The two-phase approach is well-conceived:
- **Phase 1** teaches format and structure by comparing to reference answers
- **Phase 2** rewards novel but correct reasoning paths, encouraging creative problem-solving

### Strengths

- **Modern architecture, minimal dependencies** — uses only PyTorch builtins and HuggingFace ecosystem; no special CUDA kernels needed
- **Community-first philosophy** — the project explicitly invites architectural contributions rather than just fine-tuning existing weights
- **Well-documented evolution** — the GQA + Flash Attention upgrade doc shows the migration from vanilla MHA step-by-step, making this a valuable teaching resource
- **Clean scaling** — single YAML file controls size from 138M to 2.7B; adding a new preset takes one minute
- **Test configuration** — 30-second smoke test (`configs/test_config.yaml`) catches setup errors before full training

### Considerations

| Concern | Detail | Mitigation |
|---------|--------|------------|
| **Reward signal quality** | Expert iteration quality depends entirely on the similarity threshold (0.4) and phase-switch timing | Should be tuned per dataset; start conservative and relax |
| **No distributed training** | DeepSpeed, FSDP mentioned as optional but not wired | Training >1B params on single GPU will be slow |
| **16k vocabulary** | Small by modern standards (Llama 3: 128k) | Fine for English; may underperform on multilingual/code data |
| **Inference optimisation** | Greedy/beam search only; no kernel fusion, continuous batching, or speculative decoding | Fine for research; not production-scale |
| **Scalable data pipeline** | `ReasoningDataset` loads all data into memory | For datasets >1M examples, consider memory-mapped or streaming data |

### Verdict

A **solid, from-scratch research implementation** that faithfully reproduces the architectural decisions behind 2024–2026 SOTA language models. The Expert Iteration training loop is the standout feature — it moves beyond simple supervised fine-tuning toward **self-improving reasoning**.

**Best suited for:** researchers experimenting with reasoning training techniques, developers learning transformer internals through real training runs, and anyone who wants to train a capable small-to-medium model on their own data without relying on pretrained weights.

---

## Branches

- `main` — latest development (default)

---

*Built with PyTorch. Open source. Community-driven.*