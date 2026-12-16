# Architecture — Deep Reasoning LLM

> **Reference document for the from-scratch transformer architecture with GQA, RoPE, SwiGLU, Flash Attention 2, and Pre-LayerNorm.**  
> Source: `src/model/model.py` | Config: `src/model/config.py`

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Transformer Block (End-to-End Flow)](#transformer-block-end-to-end-flow)
- [1. Grouped-Query Attention (GQA)](#1-grouped-query-attention-gqa)
  - [Mathematical Formulation](#mathematical-formulation)
  - [Memory Savings](#memory-savings)
  - [Code Walkthrough](#code-walkthrough)
- [2. Rotary Position Embeddings (RoPE)](#2-rotary-position-embeddings-rope)
  - [How RoPE Works](#how-roe-works)
  - [Frequency Computation](#frequency-computation)
- [3. SwiGLU Activation](#3-swiglu-activation)
  - [SwiGLU vs. ReLU vs. GELU](#swiglu-vs-relu-vs-gelu)
- [4. Pre-LayerNorm](#4-pre-layernorm)
  - [Why Pre-Norm?](#why-pre-norm)
- [5. Flash Attention 2](#5-flash-attention-2)
  - [When It's Used](#when-its-used)
- [6. Causal Masking](#6-causal-masking)
- [7. The Full Transformer Block](#7-the-full-transformer-block)
- [8. LM Head & Loss](#8-lm-head--loss)
- [Parameter Budget](#parameter-budget)
- [Model Configuration Reference](#model-configuration-reference)

---

## Architecture Overview

```
Token IDs ──▶ Embedding ──▶ Transformer Block × 12 ──▶ LM Head ──▶ Logits
                               │
                         ┌─────┴──────┐
                         │  Attention  │
                         │  (GQA +     │
                         │   RoPE +    │
                         │   Flash Attn│
                         │   + Causal  │
                         │   Mask)     │
                         └─────┬──────┘
                               │
                         ┌─────┴──────┐
                         │  Add & Pre-│
                         │  LayerNorm │
                         └─────┬──────┘
                               │
                         ┌─────┴──────┐
                         │  SwiGLU FFN│
                         └─────┬──────┘
                               │
                         ┌─────┴──────┐
                         │  Add & Pre-│
                         │  LayerNorm │
                         └─────┬──────┘
                               │
                         ──▶ Next Block
```

The model is a **decoder-only transformer** with:
- **12 layers** (each: Attention → Residual → LayerNorm → FFN → Residual → LayerNorm)
- **Grouped-Query Attention** (12 query heads, 4 key/value heads)
- **Rotary Position Embeddings** (applied to Q and K before attention)
- **SwiGLU** activation in the feed-forward network
- **Pre-LayerNorm** (norm before each sublayer, not after)
- **Flash Attention 2** support (when available)
- **Causal masking** (each token can only attend to itself and previous tokens)

---

## Transformer Block (End-to-End Flow)

```python
# Simplified forward pass of one transformer block
def forward(self, hidden_states, attention_mask, position_ids, past_key_values=None):
    # 1. Pre-LayerNorm on the input
    normed = self.input_layernorm(hidden_states)

    # 2. Self-attention (GQA + RoPE + Flash Attention 2 + causal mask)
    attn_output = self.attention(
        normed,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,  # KV cache for generation
    )

    # 3. Residual connection: add attention output to original input
    hidden_states = hidden_states + attn_output

    # 4. Pre-LayerNorm again
    normed = self.post_attention_layernorm(hidden_states)

    # 5. Feed-forward (SwiGLU)
    ffn_output = self.mlp(normed)

    # 6. Residual connection: add FFN output
    hidden_states = hidden_states + ffn_output

    return hidden_states
```

---

## 1. Grouped-Query Attention (GQA)

### Why GQA?

Standard multi-head attention (MHA) uses one key and value head per query head. This creates a **large KV cache** during generation (one cached KV pair per head per token). Grouped-Query Attention shares key/value heads across multiple query heads, reducing the KV cache by the group ratio.

### How It Works

```
MHA (before):                          GQA (after):
Queries:   [Q0][Q1][Q2][Q3][Q4][Q5]    Queries:   [Q0][Q1][Q2][Q3][Q4][Q5]
Keys:      [K0][K1][K2][K3][K4][K5]    Keys:      [K0][K1]   [K2][K3]   [K4][K5]
Values:    [V0][V1][V2][V3][V4][V5]    Values:    [V0][V1]   [V2][V3]   [V4][V5]
                                          │           │           │           │
                                      Groups:    Group 0    Group 1    Group 2
                                      Ratio:     3:1 (12 Q heads / 4 KV heads)
```

Each group of 3 query heads shares one key head and one value head. This is the **3:1 ratio** used in Llama 3.

### Mathematical Formulation

Let $n_q$ be the number of query heads (12), $n_{kv}$ the number of key/value heads (4), and $d_k$ the dimension per head (64).

1. **Project inputs** to Q, K, V:
   $$Q = X W_Q \quad (n_q \times d_k \text{ per token})$$
   $$K = X W_K \quad (n_{kv} \times d_k \text{ per token})$$
   $$V = X W_V \quad (n_{kv} \times d_k \text{ per token})$$

2. **Repeat K and V** to match query count:
   $$K_{\text{expanded}} = \text{repeat\_interleave}(K, n_q / n_{kv}) \quad (n_q \times d_k)$$
   $$V_{\text{expanded}} = \text{repeat\_interleave}(V, n_q / n_{kv}) \quad (n_q \times d_k)$$

3. **Compute attention scores** (with RoPE applied to Q and K first):
   $$\text{score}_{ij} = \frac{Q_i K_j^T}{\sqrt{d_k}}$$

4. **Apply causal mask** (upper triangular −∞):
   $$\text{masked\_score}_{ij} = \text{score}_{ij} + \text{mask}_{ij}$$

5. **Softmax**:
   $$A_{ij} = \frac{e^{\text{masked\_score}_{ij}}}{\sum_k e^{\text{masked\_score}_{ik}}}$$

6. **Weighted sum**:
   $$\text{output}_i = \sum_j A_{ij} V_j$$

### Memory Savings

| Attention Type | KV Cache Size (per token) | 512 Tokens |
|---------------|--------------------------|------------|
| MHA (12 heads) | 12 × 2 × 64 × 4 bytes = 6.0 KB | 3.1 MB |
| GQA (4 heads) | 4 × 2 × 64 × 4 bytes = 2.0 KB | 1.0 MB |
| **Savings** | **3× reduction** | **−2.1 MB** |

For a 12-layer model at batch size 8:
- **MHA:** 12 × 3.1 MB × 8 = 298 MB
- **GQA:** 12 × 1.0 MB × 8 = 99 MB
- **Savings: 199 MB**

### Code Walkthrough

```python
# From model.py — GroupedQueryAttention.forward()
def forward(self, x, attention_mask, position_ids, past_key_values=None):
    B, T, C = x.shape  # batch, sequence length, hidden size

    # 1. Project to Q, K, V (different projections for Q vs K/V)
    q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim)
    k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)
    v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim)

    # 2. Apply RoPE to Q and K
    q, k = self.rotary(q, k, position_ids)

    # 3. Expand K, V to match query heads (repeat_interleave)
    k = repeat_kv(k, self.num_key_value_groups)  # 4 → 12 heads
    v = repeat_kv(v, self.num_key_value_groups)  # 4 → 12 heads

    # 4. Optional KV cache update (for generation)
    if past_key_values is not None:
        k, v = update_kv_cache(past_key_values, k, v)

    # 5. Flash Attention 2 (if available) or manual attention
    if is_flash_attn_available():
        attn_output = flash_attn_func(q, k, v, causal=True)
    else:
        attn_output = manual_attention(q, k, v, attention_mask)

    # 6. Output projection
    attn_output = attn_output.reshape(B, T, -1)
    return self.o_proj(attn_output)
```

---

## 2. Rotary Position Embeddings (RoPE)

### Why RoPE?

Absolute position embeddings (learned or sinusoidal) add position information at the input. RoPE **rotates** the query and key vectors based on their position, so the attention score between two tokens naturally depends on their **relative distance**, not their absolute positions.

### How RoPE Works

For each position $p$ and head dimension pair $(2i, 2i+1)$:

$$\theta_i = 10000^{-2i / d_k}$$

$$\text{RoPE}(q_p)_{2i} = q_{p,2i} \cos(p\theta_i) - q_{p,2i+1} \sin(p\theta_i)$$
$$\text{RoPE}(q_p)_{2i+1} = q_{p,2i} \sin(p\theta_i) + q_{p,2i+1} \cos(p\theta_i)$$

This is a **rotation** in 2D space:

$$Q_{\text{rotated}} = R(\theta) \cdot Q_{\text{original}}$$

where $R(\theta)$ is the rotation matrix.

### Key Property

After RoPE, the dot product $Q_i K_j^T$ depends only on the **relative position** $(i-j)$:

$$Q_i^T K_j = Q_{\text{orig},i}^T R(\theta_{(j-i)}) K_{\text{orig},j}$$

This means:
- **Relative positioning** — the model learns to attend based on distance, not absolute position
- **Extrapolation** — RoPE can generalise to longer sequences than seen in training (unlike learned embeddings)
- **No extra parameters** — pure mathematical transformation, no learned weights

### Frequency Computation

```python
# From model.py — RotaryPositionalEmbedding
inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
# base = 10000 (default), dim = head_dim = 64
# inv_freq = [1.0, 0.668, 0.447, 0.299, ..., 5.2e-5]
```

**Frequencies per head dimension pair:**

| Dim Pair | Frequency (θ) | Period (2π/θ) |
|----------|---------------|---------------|
| (0, 1) | 1.0 | ~6 tokens |
| (2, 3) | 0.668 | ~9 tokens |
| (4, 5) | 0.447 | ~14 tokens |
| ... | ... | ... |
| (62, 63) | 0.00005 | ~125,000 tokens |

Low frequencies encode long-range dependencies; high frequencies encode local context.

---

## 3. SwiGLU Activation

### Mathematical Formulation

SwiGLU (Swish-Gated Linear Unit) is the activation function used in the feed-forward network:

$$\text{SwiGLU}(x) = \text{Swish}(x W_1) \odot (x W_2) \cdot W_3$$

where $\text{Swish}(x) = x \cdot \sigma(\beta x)$ (typically $\beta = 1$).

### In Code

```python
# From model.py — SwiGLU FFN
class SwiGLUFFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj   = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        # SwiGLU: Swish(gate(x)) * up(x)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

### SwiGLU vs. ReLU vs. GELU

| Activation | Formula | Params (FFN) | Quality (MMLU) | Compute |
|------------|---------|--------------|-----------------|---------|
| **ReLU** | $\max(0, x)$ | 2 matrices (no gate) | Baseline | Fastest |
| **GELU** | $x\Phi(x)$ | 2 matrices | +0.5% | Fast |
| **SwiGLU** | $\text{Swish}(xW_g) \odot (xW_u)$ | 3 matrices | +1.5% | Slightly slower |

SwiGLU uses **three** weight matrices instead of two, making the FFN 50% larger in parameters for the same intermediate size. However, SwiGLU consistently outperforms ReLU and GELU on language understanding benchmarks, making it the standard in modern LLMs (Llama 3, Mistral, Gemma).

---

## 4. Pre-LayerNorm

### Why Pre-Norm?

In the original transformer (Vaswani et al., 2017), LayerNorm was applied **after** the residual addition (Post-Norm):

```
Post-Norm:  x + LayerNorm(Attention(x))
Pre-Norm:   x + Attention(LayerNorm(x))
```

Pre-Norm has become the standard because:

1. **More stable training** — gradients flow through the residual path unimpeded, preventing vanishing gradients
2. **Larger learning rates** — Pre-Norm allows higher LR without divergence
3. **No warmup required** — Post-Norm needs careful LR warmup; Pre-Norm is more forgiving
4. **Used in all modern LLMs** — Llama 3, GPT-4, Mistral, Gemma all use Pre-Norm

### In Code

```python
# Pre-LayerNorm applied before each sublayer
normed_hidden = F.layer_norm(hidden_states, normalized_shape, weight, bias, eps=1e-12)
attn_output = self.attention(normed_hidden)
hidden_states = hidden_states + attn_output

normed_hidden = F.layer_norm(hidden_states, normalized_shape, weight, bias, eps=1e-12)
ffn_output = self.mlp(normed_hidden)
hidden_states = hidden_states + ffn_output
```

---

## 5. Flash Attention 2

### What It Does

Flash Attention 2 is an IO-aware exact attention algorithm that:

1. **Tiles** the Q, K, V matrices into blocks that fit in fast SRAM
2. **Computes attention** incrementally on each tile, without materialising the full $N \times N$ attention matrix
3. **Recomputes** the softmax normalisation on the fly (forward pass uses more FLOPs but fewer memory reads)

### Memory Comparison

| Attention Method | Memory Complexity | Actual for N=512, d=64, 12 heads |
|-----------------|-------------------|----------------------------------|
| Manual | $O(N^2)$ | 512² × 2 bytes × 12 = 6.3 MB |
| Flash Attention 2 | $O(N)$ | ~100 KB (tiled) |
| **Savings** | **Quadratic → Linear** | **~60× reduction** |

### When It's Used

```python
if is_flash_attn_available() and attention_mask is None:
    # Flash Attention 2 path — no explicit attention mask needed
    # (causal masking is handled internally)
    attn_output = flash_attn_func(q, k, v, causal=True)
else:
    # Manual fallback — for inference with KV cache
    attn_output = manual_attention(q, k, v, attention_mask)
```

**Flash Attention is NOT used during generation** because the KV cache makes manual attention more efficient (only computing attention for the new token, not the full sequence).

---

## 6. Causal Masking

Each token can only attend to itself and preceding tokens:

```
Token 0: ✓
Token 1: ✓ ✓
Token 2: ✓ ✓ ✓
Token 3: ✓ ✓ ✓ ✓
...

Mask matrix (upper triangular = -inf):
[[  0, -inf, -inf, -inf],
 [  0,   0, -inf, -inf],
 [  0,   0,   0, -inf],
 [  0,   0,   0,   0]]
```

This is applied after the dot product and before softmax:

```python
mask = torch.triu(torch.full((T, T), float('-inf')), diagonal=1)
scores = scores + mask  # Future tokens get -inf → softmax(0) = 0
```

---

## 7. The Full Transformer Block

```python
# Complete forward pass of one layer
class ReasoningDecoderLayer(nn.Module):
    def forward(self, hidden_states, attention_mask, position_ids, past_key_values=None):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, attention_mask, position_ids, past_key_values)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states
```

**Flow with tensor shapes** (batch=2, seq=4, hidden=768):

| Step | Tensor Shape | Operation |
|------|-------------|-----------|
| Input | (2, 4, 768) | Token embeddings |
| After LayerNorm | (2, 4, 768) | Pre-attention normalisation |
| After Attention | (2, 4, 768) | GQA with RoPE |
| After Residual | (2, 4, 768) | hidden = hidden + attn_output |
| After LayerNorm | (2, 4, 768) | Post-attention normalisation |
| After FFN | (2, 4, 768) | SwiGLU (intermediate: 3072) |
| After Residual | (2, 4, 768) | hidden = hidden + ffn_output |
| **Output** | **(2, 4, 768)** | Ready for next layer |

---

## 8. LM Head & Loss

### Language Model Head

The final projection from hidden states to vocabulary logits:

```python
self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
```

For the small model:
- Input: (batch, seq, 768) — final hidden states
- Weight: (16000, 768) — tied with embedding weights
- Output: (batch, seq, 16000) — logits for each vocab token

### Weight Tying

```python
# Embedding and LM head share the same weights
self.lm_head.weight = self.model.embed_tokens.weight
```

This halves the embedding parameter count (from 12.3M to 6.15M for 16k vocab) and is standard practice for decoder-only LMs.

### Loss Computation

```python
# Cross-entropy loss with shift
loss_fct = nn.CrossEntropyLoss()
shift_logits = logits[..., :-1, :].contiguous()     # Predict next token
shift_labels = labels[..., 1:].contiguous()          # Target = next token
loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1))
```

The logits are **shifted** so that the model predicts the next token at each position. Positions with `-100` labels (padding) are ignored.

---

## Parameter Budget

### Small Model (138M) — Default Config

| Component | Parameters | % of Total | Calculation |
|-----------|-----------|------------|-------------|
| Embedding | 12.3M | 8.9% | 768 × 16000 |
| Attention (per layer) | 3.5M × 12 = 42.2M | 30.6% | Q: 768×768, K: 768×256, V: 768×256, O: 768×768 |
| FFN (per layer) | 3.5M × 12 = 42.2M | 30.6% | Gate: 768×3072, Up: 768×3072, Down: 3072×768 |
| LayerNorm (per layer) | 1.5K × 12 = 18K | 0.01% | 2 × 768 × 2 (weight+bias) |
| LM Head | 12.3M | 8.9% | 16000 × 768 (tied with embedding) |
| **Total** | **~138M** | **100%** | |

### Scaling to Larger Models

| Preset | Hidden | Layers | Heads | KV Heads | Params |
|--------|--------|--------|-------|----------|--------|
| Small | 768 | 12 | 12 | 4 | 138M |
| Medium | 1024 | 24 | 16 | 4 | 350M |
| Large | 1536 | 24 | 16 | 4 | 760M |
| XLarge | 2048 | 24 | 32 | 8 | 1.3B |
| XXLarge | 2560 | 32 | 32 | 8 | 2.7B |

---

## Model Configuration Reference

From `src/model/config.py`:

```python
@dataclass
class ReasoningLLMConfig(PretrainedConfig):
    model_type = "reasoning_llm"

    vocab_size: int = 50000
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_key_value_heads: Optional[int] = None  # None = MHA, 4 = GQA
    intermediate_size: int = 3072
    max_position_embeddings: int = 512
    hidden_act: str = "swiglu"
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    use_cache: bool = True
    tie_word_embeddings: bool = True
    rope_theta: float = 10000.0
    attention_bias: bool = False
    mlp_bias: bool = False
```

| Parameter | Default | Effect | Tuning Guidance |
|-----------|---------|--------|-----------------|
| `hidden_size` | 768 | Core dimension throughout the model | Must be divisible by `num_attention_heads` |
| `num_hidden_layers` | 12 | Depth of the transformer | Deeper = better reasoning, more compute |
| `num_attention_heads` | 12 | Number of query heads | Typically 1–2× `num_key_value_heads` |
| `num_key_value_heads` | 4 | KV heads for GQA | Set to `num_attention_heads` for MHA, less for GQA |
| `intermediate_size` | 3072 | FFN hidden dimension | Usually 4× `hidden_size` for SwiGLU (since 3 matrices) |
| `max_position_embeddings` | 512 | Max sequence length | Longer = more VRAM, better long-context |
| `rope_theta` | 10000.0 | RoPE base frequency | Higher = longer effective context |
| `hidden_dropout_prob` | 0.1 | Dropout on embeddings | 0.0–0.2; higher for smaller datasets |
| `layer_norm_eps` | 1e-12 | LayerNorm stability | Keep at 1e-12 unless numerical issues |
| `use_cache` | True | KV cache for inference | Must be True for generation, False for training |

---

*See [`SCALING_GUIDE.md`](docs/SCALING_GUIDE.md) for scaling presets and [`TRAINING_GUIDE.md`](docs/TRAINING_GUIDE.md) for training setup.*