# Architecture Explained — Deep Reasoning LLM

> **A friendly, intuition-first walk through the transformer. No prior LLM experience required.**  
> For the formal reference, see [`ARCHITECTURE.md`](./ARCHITECTURE.md).

---

## Table of Contents

- [The Big Picture](#the-big-picture)
- [A Token's Journey (Forward Pass)](#a-tokens-journey-forward-pass)
- [1. Embedding — From Token to Vector](#1-embedding--from-token-to-vector)
- [2. Rotary Position Embeddings (RoPE) — Where Am I?](#2-rotary-position-embeddings-rope--where-am-i)
- [3. Grouped-Query Attention (GQA) — Who Should I Pay Attention To?](#3-grouped-query-attention-gqa--who-should-i-pay-attention-to)
- [4. SwiGLU — Making Sense of What I Learned](#4-swiglu--making-sense-of-what-i-learned)
- [5. Pre-LayerNorm — Keeping Things Stable](#5-pre-layernorm--keeping-things-stable)
- [6. Flash Attention 2 — Speed](#6-flash-attention-2--speed)
- [7. The Stack — 12 Layers Deep](#7-the-stack--12-layers-deep)
- [8. LM Head — From Vectors to Words](#8-lm-head--from-vectors-to-words)
- [Why This Architecture Works](#why-this-architecture-works)

---

## The Big Picture

Think of the model as a **reading and thinking machine**.

You give it a sequence of tokens (words, numbers, symbols). It reads them one by one, builds an internal representation of what they mean together, and then predicts the next token.

The architecture has three main parts:

```
Input Tokens → Embeddings → 12 Transformer Layers → Output Logits → Next Token
```

Each **transformer layer** does two things:
1. **Attention** — look at all the other tokens and figure out which ones matter for this one
2. **Feed-forward** — process what you learned from attention into a richer representation

The model stacks **12 of these layers** in sequence. Layer 1 learns simple patterns. Layer 12 understands complex reasoning.

---

## A Token's Journey (Forward Pass)

Let's follow a single token through the model. Say our input is:

> `"The sum of 15 and 20 is"`

Our tokenizer splits this into tokens, each becoming a number. For this walkthrough, let's follow the token representing **"sum"**.

### Step 0: Token IDs

```
"The"  → token ID 342
"sum"  → token ID 891    ← we'll follow this one
"of"   → token ID 167
"15"   → token ID 1204
"and"  → token ID 98
"20"   → token ID 1302
"is"   → token ID 203
```

### Step 1: Embedding — From Token to Vector

The token ID `891` (for "sum") is a single integer. The model can't work with integers directly — it needs a **vector** (a list of numbers).

The embedding layer is a lookup table: each of the 16,000 possible tokens has its own 768-dimensional vector.

| Concept | What it means |
|---------|---------------|
| **Token ID 891** | Just the number 891 |
| **Embedding vector** | A list of 768 floats, learned during training |
| **What it represents** | "Sum" in all its contexts — addition, total, amount, result |

So `891` becomes a vector like `[0.23, -0.45, 0.12, ..., 0.67]` with 768 numbers.

### Step 2: Position — Where Am I?

The model needs to know **where** "sum" appears in the sequence. A transformer processes all tokens at once — without position info, it sees a bag of words.

**RoPE** (Rotary Position Embedding) solves this by **rotating** the embedding vector by an angle that depends on the token's position.

- Token at position 0 ("The") → rotated by 0°
- Token at position 1 ("sum") → rotated by θ₁
- Token at position 2 ("of") → rotated by θ₂

The rotation is clever: after rotation, the dot product between two token vectors automatically encodes **how far apart** they are.

> **Analogy:** Think of tokens as dancers on a stage. RoPE is the choreography — it tells each dancer where to stand so the model knows who's next to whom.

### Step 3: Attention — Who Matters?

Now the model asks: **"For predicting the next word after 'sum', which other words should I look at?"**

This is the **attention mechanism**. Each token produces three vectors:

| Vector | Role | Analogy |
|--------|------|---------|
| **Query (Q)** | What am I looking for? | A search query |
| **Key (K)** | What information do I have? | A search index |
| **Value (V)** | My actual content | The web page itself |

The model computes attention scores by comparing every **Query** with every **Key**:

```
score("sum", "sum")    = 0.8   ← "sum" is relevant to itself
score("sum", "15")     = 0.9   ← "15" is very relevant (it's the first operand!)
score("sum", "and")    = 0.3   ← "and" is less relevant
score("sum", "20")     = 0.85  ← "20" is very relevant (second operand)
score("sum", "is")     = 0.6   ← "is" somewhat relevant
```

These scores become weights via **softmax** (which forces them to sum to 1), and the output is a weighted average of all the **Value** vectors.

#### Grouped Query Attention (GQA)

Our model uses **12 Query heads** but only **4 Key/Value heads** (a 3:1 ratio).

| Approach | Q heads | K heads | V heads | Memory |
|----------|---------|---------|---------|--------|
| Full MHA | 12 | 12 | 12 | High |
| **GQA (ours)** | **12** | **4** | **4** | **Medium** |
| MQA | 12 | 1 | 1 | Low |

Why? Multiple query heads look at the same key-value pairs. This saves memory (smaller KV cache during generation) without sacrificing much quality. Each group of 3 query heads shares one KV head.

> **Analogy:** You have 12 detectives (queries) investigating a case. Instead of each having their own informant, they work in 3 teams of 4, each team sharing one informant (key-value head). Same investigation quality, half the paperwork.

### Step 4: SwiGLU — Making Sense

After attention, each token has a new vector that now includes information from other tokens. But this vector needs to be **processed** — the model needs to transform it into something richer.

**SwiGLU** is the activation function. It's a gated mechanism:

```
output = (silu(x · W_gate) * (x · W_up)) · W_down
```

| Part | What it does |
|------|-------------|
| `x · W_gate` | Learn a "gate" value — how much to let through |
| `silu()` | Smooth gating function (like a soft on/off switch) |
| `x · W_up` | Learn the actual transformation |
| `*` | Element-wise multiply — gate controls what passes |
| `· W_down` | Project back to model dimension |

SwiGLU has **3 weight matrices** (instead of 2 for plain ReLU). This extra matrix acts as a learned filter — it can selectively amplify or suppress different features.

> **Analogy:** Think of SwiGLU as a sound mixing board. The gate controls each channel's volume. Only the important signals get through, the noise gets turned down.

### Step 5: LayerNorm — Staying Stable

Deep networks have a problem: values can grow or shrink uncontrollably through layers. **LayerNorm** fixes this by normalizing each token's vector to have mean 0 and standard deviation 1, then applying a learned scale and shift.

Our model applies LayerNorm **before** each sub-layer (Pre-LN), which is more stable for training than applying it after (Post-LN).

```
Before:  Attention → LayerNorm → FFN → LayerNorm  (Post-LN, unstable)
After:   LayerNorm → Attention → LayerNorm → FFN   (Pre-LN, stable)
```

### Step 6: Flash Attention 2 — Making It Fast

Standard attention computes a full attention matrix of size `sequence_length × sequence_length`. For a sequence of 512 tokens, that's 262,144 entries — manageable. But it's slow because it reads and writes to GPU memory many times.

**Flash Attention 2** tiles the computation so it fits entirely in the fast on-chip SRAM, avoiding slow global memory reads. It's 2-4× faster with no approximation.

In our model, this happens automatically — PyTorch's `F.scaled_dot_product_attention` uses Flash Attention when running on a compatible GPU.

### Step 7: The Stack — 12 Layers Deep

After one transformer layer, our token's vector has been:
1. Augmented with context from other tokens (attention)
2. Transformed into a richer representation (SwiGLU)
3. Normalized for stability (LayerNorm)

But one pass isn't enough. The model stacks **12 identical layers**:

```
Layer 1:   "sum" + context → shallow understanding
Layer 2:   deeper patterns
Layer 3:   even more abstract
...
Layer 12:  "sum" fully understood in context → "15 + 20 = 35"
```

Each layer builds on the previous one. Early layers learn syntax and local patterns. Middle layers learn semantic relationships. Late layers handle complex reasoning.

> **Analogy:** Reading a sentence. First you see individual words. Then you see grammar. Then you understand meaning. Then you can answer questions about it.

### Step 8: LM Head — From Vectors to Words

After 12 layers, the final vector for "sum" (now at position 1) is a rich 768-dimensional representation. The **LM head** (a linear layer) projects it to 16,000 scores — one for each token in the vocabulary:

```
[-3.2, 1.5, 0.7, ..., 8.9, -0.4, 2.1]
  ↓
Token  "the" has score -3.2  (unlikely)
Token  "35" has score  8.9   (very likely!)  ← the answer
Token  "and" has score 0.7   (somewhat likely)
```

Wait — we're predicting the next token AFTER "sum", not the answer. Actually, the model predicts token-by-token. The final token "is" would predict what comes next:

```
After "The sum of 15 and 20 is" → predicts "35" with high confidence
```

---

## Why This Architecture Works

Every design choice has a reason:

| Component | Problem it solves | Why this choice |
|-----------|-------------------|-----------------|
| **GQA** | Memory grows with sequence length | 3:1 Q:K ratio saves 66% KV cache vs MHA |
| **RoPE** | Need position info without extra params | Rotation preserves relative distances naturally |
| **SwiGLU** | Plain ReLU loses information | Gated mechanism lets model selectively filter |
| **Pre-LN** | Deep networks are hard to train | Normalization before each sub-layer stabilizes gradients |
| **Flash Attn 2** | Attention is memory-bandwidth bound | Fits computation in fast SRAM, 2-4× faster |
| **12 layers** | One layer isn't deep enough for reasoning | Empirically, 12 layers is the sweet spot for 110M params |

---

## Architecture at a Glance

| Parameter | Value | Why |
|-----------|-------|-----|
| Hidden dimension | 768 | Balances expressiveness vs compute |
| Layers | 12 | Deep enough for reasoning at 110M scale |
| Attention heads (Q) | 12 | One head per 64 dimensions (768/12) |
| KV heads | 4 | GQA ratio 3:1 |
| Head dimension | 64 | Standard, works well with Flash Attention |
| FFN hidden dim | 3072 | 4× expansion (768 × 4) with SwiGLU's 3 matrices |
| Vocabulary | 16,000 | SentencePiece Unigram, balanced for reasoning |
| Sequence length | 512 | Sufficient for math problems, keeps memory reasonable |
| Parameters | ~110M | Small enough to train on consumer GPUs |

---

## The Intuition in One Paragraph

Your input sentence enters as a bag of token IDs. The embedding layer gives each token a vector meaning. RoPE tags each vector with its position. Then 12 transformer layers take turns: each layer first lets every token "look at" every other token (attention), merging their information through GQA. Then it processes that merged information through a smart gate (SwiGLU) that filters what matters. LayerNorm keeps everything stable throughout. Finally, the LM head turns the last token's vector into a probability distribution over the vocabulary. The token with the highest score is the model's prediction.

---

## Next Steps

- **See the formal spec:** [`ARCHITECTURE.md`](./ARCHITECTURE.md) — math, code, configs
- **Run it yourself:** [`QUICKSTART.md`](./QUICKSTART.md) — train and generate
- **Dive into training:** [`docs/TRAINING_GUIDE.md`](./docs/TRAINING_GUIDE.md) — hyperparameters and optimization
- **Self-improving loop:** [`EXPERT_ITERATION_READY.md`](./EXPERT_ITERATION_READY.md) — how the model trains itself