# Architecture — LLM Self-Attention

> Reference document for the Deep Reasoning Transformer architecture.

---

## Overview

A from-scratch transformer language model implementing the architectural decisions behind Llama 3, Mistral, Gemma, and Phi-3. Designed for reasoning tasks with chain-of-thought capabilities.

| Property | Value |
|----------|-------|
| Parameters | ~190M (base), scalable to 2.7B |
| Hidden dimension | 768 |
| Layers | 12 |
| Attention heads | 12 |
| KV heads (GQA) | 4 |
| FFN intermediate | 3072 |
| Vocab size | 50,000 |
| Context length | 512 (configurable) |
| Tokenizer | SentencePiece Unigram |

---

## Core Components

### 1. Grouped-Query Attention (GQA)

Reduces KV-cache memory by sharing key/value heads across multiple query heads.

```
Queries: 12 heads  →  each query head attends to its group
Keys:      4 heads  →  shared across 3 query heads each
Values:    4 heads  →  shared across 3 query heads each
```

- **Before:** Vanilla MHA — 12 heads for Q, K, V independently
- **After:** GQA — 12 Q-heads, 4 KV-heads (3:1 ratio)
- **Benefit:** ~3× reduction in KV-cache memory with minimal quality loss

### 2. Flash Attention 2

IO-aware exact attention algorithm. Tiled computation over the attention matrix to minimize HBM reads/writes.

- **Memory:** O(n) instead of O(n²) for the attention matrix
- **Speed:** 2–4× faster than vanilla attention on modern GPUs
- **Implementation:** Uses `torch.nn.functional.scaled_dot_product_attention` (PyTorch 2.0+)

### 3. Rotary Position Embeddings (RoPE)

Encodes position through rotation of the query/key vectors rather than adding positional embeddings.

$$
\text{RoPE}(x, m) = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix} \begin{pmatrix} x_0 \\ x_1 \end{pmatrix}
$$

- **Benefits:** Relative position encoding, no learned parameters, extrapolates to longer sequences
- **Base frequency:** 10,000 (configurable)

### 4. SwiGLU Activation

$$
\text{SwiGLU}(x) = \text{SwiGLU}_{\beta}(x \cdot W_1) \odot (x \cdot W_2)
$$

- Uses Swish (SiLU) gating mechanism instead of ReLU
- ~3× wider intermediate dimension compensates for the gating parameter cost
- Used in all modern LLMs (Llama 2/3, Mistral, Gemma)

### 5. Pre-LayerNorm

Layer normalization applied *before* each sublayer rather than after:

```
x → LayerNorm → Attention → + x → LayerNorm → FFN → + x
```

- **Benefit:** More stable training, especially at deeper depths
- **Normalization:** RMSNorm (computationally cheaper than full LayerNorm)

### 6. Causal Masking

Upper-triangular mask ensures each token can only attend to itself and preceding tokens:

$$
\text{mask}_{ij} = \begin{cases} 0 & i \geq j \\ -\infty & i < j \end{cases}
$$

Applied in the attention softmax for autoregressive generation.

---

## Transformer Block Flow

```
Input (x)
    │
    ▼
RoPE ────────┐
    │         │
    ▼         │
RMSNorm ◄────┘
    │
    ▼
Grouped-Query Attention (Flash Attention 2)
    │
    ▼
Residual (+) ──── x
    │
    ▼
RMSNorm
    │
    ▼
SwiGLU FFN
    │
    ▼
Residual (+) ──── x
    │
    ▼
Output (next layer)
```

---

## Scaling Presets

| Preset | Params | Hidden | Layers | Heads | KV Heads | VRAM |
|--------|--------|--------|--------|-------|----------|------|
| Nano | 138M | 512 | 8 | 8 | 4 | ~4 GB |
| Base | 190M | 768 | 12 | 12 | 4 | ~6 GB |
| Medium | 460M | 1024 | 16 | 16 | 8 | ~12 GB |
| Large | 1.2B | 1536 | 24 | 24 | 8 | ~24 GB |
| XLarge | 2.7B | 2048 | 32 | 32 | 8 | ~48 GB |

---

## Training Strategy

### Expert Iteration (Self-Improvement)

Three-phase training:

1. **Dataset comparison** (steps 0–100) — train on curated data to establish baseline
2. **Automatic mode** (step 100+) — model generates 6 samples per question, keeps top 3
3. **Similarity filter** — 40% word overlap threshold to filter redundant samples

### Loss Schedule

- Cosine learning rate decay
- Moving average loss tracking
- Validation loss every 50 steps

---

## File Layout

```
llm_self-attention/
├── configs/                  # YAML configs (base, presets, test)
├── src/
│   ├── model/
│   │   ├── config.py         # ReasoningLLMConfig (HF-compatible)
│   │   ├── model.py          # Transformer, GQA, RoPE, SwiGLU
│   ├── tokenizer/            # SentencePiece training + inference
│   ├── data/                 # Dataset loading + preprocessing
│   ├── training/             # Trainer, expert iteration, verifier
│   └── utils/                # Helpers
├── scripts/                  # train.py, inference.py, validation
└── data/                     # train/eval JSONL datasets
```