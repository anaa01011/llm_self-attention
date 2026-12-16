# Tokenization — Deep Reasoning LLM

> **Complete reference for SentencePiece Unigram tokenization, training, and usage.**  
> Source: `src/tokenizer/` | Script: `scripts/train_tokenizer.py`

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Algorithm: Unigram Language Model](#algorithm-unigram-language-model)
  - [How Unigram Works](#how-unigram-works)
  - [Unigram vs. BPE vs. WordPiece](#unigram-vs-bpe-vs-wordpiece)
- [Tokenizer Training](#tokenizer-training)
  - [Data Preparation](#data-preparation)
  - [Training Parameters](#training-parameters)
  - [Training Command](#training-command)
- [Special Tokens](#special-tokens)
  - [Standard Tokens](#standard-tokens)
  - [Reasoning Tokens](#reasoning-tokens)
- [HuggingFace Integration](#huggingface-integration)
  - [ReasoningLLMTokenizer](#reasoningllmtokenizer)
  - [Saving & Loading](#saving--loading)
- [Usage Patterns](#usage-patterns)
  - [Basic Tokenization](#basic-tokenization)
  - [Batch Tokenization](#batch-tokenization)
  - [Decoding](#decoding)
- [Vocabulary Analysis](#vocabulary-analysis)
  - [Vocabulary Size Considerations](#vocabulary-size-considerations)
  - [Inspecting the Vocabulary](#inspecting-the-vocabulary)
- [Troubleshooting](#troubleshooting)

---

## Architecture Overview

```
Raw Text                    SentencePiece                  HuggingFace
Corpus                      Unigram Model                  Tokenizer
   │                              │                              │
   ▼                              ▼                              ▼
┌────────┐                ┌──────────────┐              ┌──────────────────┐
│ *.txt   │─────train─────▶│ tokenizer.   │─────wrap────▶│ ReasoningLLM     │
│ *.jsonl │                │ model        │              │ Tokenizer        │
└────────┘                └──────────────┘              └──────────────────┘
                                                               │
                                                          ┌────┴────┐
                                                          │  encode  │  decode
                                                          ▼         ▼
                                                     ┌────────┐ ┌────────┐
                                                     │ IDs     │ │ Text   │
                                                     └────────┘ └────────┘
```

The tokenizer pipeline has two layers:

1. **SentencePiece Unigram** — the core subword tokenizer. Trained on raw text data. Produces a `.model` file.
2. **ReasoningLLMTokenizer** — a HuggingFace-compatible wrapper that adds special tokens and integrates with the transformers ecosystem.

---

## Algorithm: Unigram Language Model

### How Unigram Works

The Unigram algorithm finds the **optimal subword segmentation** by treating each possible subword token as a symbol in a unigram language model:

**Training phase:**
1. Start with a large seed vocabulary (all characters + common byte pairs)
2. For each subword token, compute its **loss contribution** — how much the overall likelihood decreases if we remove it
3. Iteratively prune the lowest-loss tokens until the target vocabulary size is reached
4. The final vocabulary consists of the subwords that maximise the likelihood of the training data

**Segmentation phase (at inference):**
Given input text, the tokenizer finds the most likely segmentation under the trained model:

```
Input: "transformer"
Possible segmentations (with probabilities):
    ["trans", "former"]  → P = 0.7
    ["transf", "ormer"]  → P = 0.2
    ["t", "r", "a", ...] → P = 0.01
    ...

Output: ["trans", "former"]  (most likely)
```

**Mathematical formulation:**

The tokenizer finds the segmentation $x = (x_1, ..., x_M)$ that maximises:

$$
P(x) = \prod_{i=1}^{M} P(x_i)
$$

where $P(x_i)$ is the unigram probability of subword $x_i$ (estimated from the training data).

This is computed efficiently using the **Viterbi algorithm** (dynamic programming over the lattice of possible segmentations).

### Unigram vs. BPE vs. WordPiece

| Property | Unigram (this model) | BPE (GPT, Llama) | WordPiece (BERT) |
|----------|---------------------|-------------------|-------------------|
| **Training direction** | Top-down (prune vocabulary) | Bottom-up (merge pairs) | Bottom-up (merge pairs) |
| **Segmentation** | Probabilistic (Viterbi) | Deterministic (greedy merge) | Deterministic (greedy merge) |
| **Pre-tokenisation** | None (character-level) | Whitespace+punctuation | Whitespace+punctuation |
| **Handles CJK** | ✅ Yes (character-level) | ❌ Needs pre-tokeniser | ❌ Needs pre-tokeniser |
| **Handles code** | ✅ Good | ✅ Good | ⚠️ Moderate |
| **Vocabulary efficiency** | High (learns optimal subwords) | Medium | Medium |
| **Training speed** | Slow (iterative pruning) | Fast (linear merges) | Fast (linear merges) |

**Why Unigram for this project:**
- **No pre-tokenisation** — handles any script (Latin, CJK, Arabic, code) without language-specific rules
- **Better rare token handling** — byte-fallback means any character can be represented
- **Probabilistic segmentation** — more linguistically meaningful subwords for reasoning tasks
- **Same algorithm as T5, XLNet, ALBERT** — well-tested in research

---

## Tokenizer Training

### Data Preparation

The tokenizer is trained on **raw text files** — no JSON, no formatting. Each file should contain one document per line (or plain text):

```
data/raw/
├── wikipedia.txt        # General knowledge
├── books.txt            # Literary text
├── code.txt             # Programming languages
├── math.txt             # Mathematical proofs and problems
└── reasoning.txt        # Chain-of-thought examples
```

**Minimum data size:** ~100 MB of text for a 16k vocabulary. For better quality, aim for 1 GB+.

### Training Parameters

From `src/tokenizer/trainer.py`:

```python
class TokenizerTrainer:
    def __init__(
        self,
        vocab_size=16000,          # Target vocabulary size
        character_coverage=0.9995,  # % of characters to cover
        model_type="unigram",       # Algorithm
    ):
```

**Parameters explained:**

| Parameter | Default | Description | Trade-off |
|-----------|---------|-------------|-----------|
| `vocab_size` | 16000 | Number of subword tokens | Larger = better representation, more model parameters |
| `character_coverage` | 0.9995 | % of unique characters to cover | Lower = smaller vocab, may miss rare characters |
| `model_type` | "unigram" | Algorithm choice | Unigram (best), BPE, char, word |
| `split_digits` | False | Split digits into individual tokens | True = better for math (each digit is a token) |
| `byte_fallback` | True | Fallback to byte-level for unknown chars | Essential for handling any input |

### Training Command

```bash
python scripts/train_tokenizer.py \
    --data_dir data/raw \
    --output_dir tokenizer \
    --vocab_size 16000 \
    --character_coverage 0.9995
```

**What gets created:**

```
tokenizer/
├── tokenizer.model           # SentencePiece model file (binary)
├── tokenizer_config.json     # HuggingFace tokenizer config
└── special_tokens_map.json   # Special token ID mappings
```

**Training progress output:**

```
Loading data from data/raw...
Found 5 files, 245 MB total text
Training SentencePiece tokenizer...
  Model type: unigram
  Vocabulary size: 16000
  Character coverage: 0.9995
✓ Tokenizer trained in 45.2 seconds
Vocabulary size: 16000 (includes 8 special tokens)
Sample encodings:
  "Hello world" → [42, 187, 903, 5]
  "transformer" → [156, 8921]
  "self-attention" → [231, 17, 5892, 401]
✓ Tokenizer saved to tokenizer/
```

---

## Special Tokens

### Standard Tokens

| Token | ID | Purpose |
|-------|----|---------|
| `<pad>` | 0 | Padding — fills sequences to equal length in batches |
| `<unk>` | 1 | Unknown — replaces characters not in vocabulary |
| `<s>` | 2 | Start of sequence — marks the beginning of text |
| `</s>` | 3 | End of sequence — stops generation; marks text boundaries |

These are the standard HuggingFace special tokens, following the SentencePiece convention.

### Reasoning Tokens

| Token | ID | Visual | Purpose |
|-------|----|--------|---------|
| ` thinking` | 4 | `[THINK]` | Begins the chain-of-thought reasoning section |
| ` response` | 5 | `[RESP]` | Ends reasoning, begins the final answer |
| `<step>` | 6 | `[STEP]` | Separator between individual reasoning steps |
| `<conclusion>` | 7 | `[CONC]` | Wraps the final extracted answer |

**How they work in practice:**

```
Input to model:
<s>If a train travels at 60 mph for 2.5 hours, how far does it travel?
 thinkingTo find distance, I use the formula: distance = speed × time.
<step>Speed = 60 mph, time = 2.5 hours.
<step>Distance = 60 × 2.5 = 150 miles.
 response
<conclusion>150 miles</conclusion></s>

Token IDs:
[2, 42, 187, ..., 4, 156, 231, ..., 6, 231, 401, ..., 5, 7, 42, ..., 3]
```

**Why these tokens matter:**
- They teach the model to **separate reasoning from answering**
- The `<conclusion>` tag makes answers **programmatically extractable**
- At inference, you can prompt with " thinking" to trigger structured reasoning

---

## HuggingFace Integration

### ReasoningLLMTokenizer

**File:** `src/tokenizer/tokenizer.py` → `ReasoningLLMTokenizer`

A full HuggingFace-compatible tokenizer that wraps the SentencePiece model:

```python
class ReasoningLLMTokenizer(PreTrainedTokenizer):
    vocab_files_names = {"vocab_file": "tokenizer.model"}
    model_input_names = ["input_ids", "attention_mask"]
```

**Why a custom wrapper instead of using SentencePiece directly?**

| Feature | SentencePiece (raw) | ReasoningLLMTokenizer |
|---------|-------------------|----------------------|
| HuggingFace `from_pretrained` | ❌ | ✅ |
| AutoModelForCausalLM integration | ❌ | ✅ |
| `__call__` method (encode) | ❌ (`sp.encode`) | ✅ |
| Batch encoding + padding | ❌ Manual | ✅ `tokenizer(prompts, padding=True)` |
| Save/load pipeline | ❌ Manual | ✅ `save_pretrained` / `from_pretrained` |
| Special token management | ❌ | ✅ |

### Saving & Loading

```python
# Save
tokenizer.save_pretrained("tokenizer/")

# Load
from src.tokenizer import load_tokenizer
tokenizer = load_tokenizer("tokenizer/tokenizer.model")
# Or via HuggingFace:
tokenizer = ReasoningLLMTokenizer.from_pretrained("tokenizer/")
```

---

## Usage Patterns

### Basic Tokenization

```python
from src.tokenizer import load_tokenizer

tokenizer = load_tokenizer("tokenizer/tokenizer.model")

# Encode
text = "Hello, world!"
tokens = tokenizer(text)
# Returns: {'input_ids': [42, 17, 903, 5], 'attention_mask': [1, 1, 1, 1]}

# Encode with PyTorch tensors
tokens = tokenizer(text, return_tensors="pt")
# input_ids: torch.tensor([[42, 17, 903, 5]])

# Decode
tokenizer.decode([42, 17, 903, 5])  # "Hello, world!"

# Decode with special tokens
tokenizer.decode([2, 42, 17, 903, 5, 3], skip_special_tokens=True)
# "Hello, world!"  (<s> and </s> removed)
```

### Batch Tokenization

```python
prompts = [
    "What is 2+2?",
    "Explain gravity.",
    "Write a poem.",
]

# Batch encode with padding
batch = tokenizer(
    prompts,
    padding=True,           # Pad to longest sequence
    truncation=True,        # Truncate to max_length
    max_length=512,         # Maximum sequence length
    return_tensors="pt",    # Return PyTorch tensors
)

print(batch["input_ids"].shape)     # (3, max_length_in_batch)
print(batch["attention_mask"].shape) # (3, max_length_in_batch)
```

### Decoding

```python
# Basic decode
tokenizer.decode(token_ids)

# Skip special tokens (clean output)
tokenizer.decode(token_ids, skip_special_tokens=True)

# Clean up spaces (SentencePiece adds leading spaces)
tokenizer.decode(token_ids, clean_up_tokenization_spaces=True)

# Decode batch
tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=True)
```

---

## Vocabulary Analysis

### Vocabulary Size Considerations

| Vocab Size | Parameters (embedding) | Training Data Needed | Best For |
|-----------|----------------------|---------------------|----------|
| **8,000** | 768 × 8k = 6.1M | ~50 MB text | English-only, small models |
| **16,000** | 768 × 16k = 12.3M | ~100 MB text | Default — good balance |
| **32,000** | 768 × 32k = 24.6M | ~500 MB text | Multilingual, code-heavy |
| **50,000** | 768 × 50k = 38.4M | ~1 GB text | General purpose (Llama 2 size) |

**Embedding parameter impact:**
```
Embedding params = hidden_size × vocab_size

16k vocab: 768 × 16000 = 12.3M params  (8.9% of 138M model)
50k vocab: 768 × 50000 = 38.4M params  (21.8% of 176M model)
```

The embedding layer is the **largest single parameter block** in the model. A larger vocabulary improves tokenisation quality but costs proportionally more parameters.

### Inspecting the Vocabulary

```python
tokenizer = load_tokenizer("tokenizer/tokenizer.model")

# Get vocab size
print(tokenizer.vocab_size)  # 16000

# Get all tokens
vocab = tokenizer.get_vocab()
# Returns: {token_str: token_id, ...}

# Find tokens by ID
for i in range(20):
    print(f"ID {i}: {tokenizer.decode([i])!r}")

# Sample output:
# ID 0: '<pad>'
# ID 1: '<unk>'
# ID 2: '<s>'
# ID 3: '</s>'
# ID 4: '▁thinking'  (▁ = space in SentencePiece)
# ID 5: '▁response'
# ID 6: '<step>'
# ID 7: '<conclusion>'
# ID 8: '▁'
# ID 9: 'the'
# ID 10: '▁a'
# ...
```

---

## Troubleshooting

| Problem | Cause | Solution |
|---------|-------|----------|
| **Many `<unk>` tokens** | Vocab too small for the data | Increase `vocab_size` or `character_coverage` |
| **Tokenizer very slow** | Large vocabulary on CPU | Use GPU or reduce vocab size |
| **Generated text has no spaces** | SentencePiece leading-space convention | Use `clean_up_tokenization_spaces=True` |
| **Special tokens not recognised** | Tokenizer not wrapped in `ReasoningLLMTokenizer` | Use `load_tokenizer()` or `ReasoningLLMTokenizer.from_pretrained()` |
| **Tokenizer.train() hangs** | Not enough training data | Add more raw text files |
| **"The model was not trained"** | `tokenizer.model` doesn't exist | Run `python scripts/train_tokenizer.py` first |
| **Uneven batch after padding** | `attention_mask` not used | Always pass `attention_mask` to the model |

---

*See [`DATASET_PIPELINE.md`](DATASET_PIPELINE.md) for how the tokenizer connects to the data pipeline.*