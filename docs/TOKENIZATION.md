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
| `</s>` | 3 | End of sequence — stops generation; marks document boundaries |

### Reasoning Tokens

These are added to the SentencePiece vocabulary **after** training (via `add_tokens()`):

| Token | ID | Purpose |
|-------|----|---------|
| ` thinking` | 4 | Begin chain-of-thought reasoning |
| ` response` | 5 | End reasoning / begin final answer |
| `<step>` | 6 | Reasoning step delimiter |
| `<conclusion>` | 7 | Final answer wrapper |

**Token ID reservation:** IDs 0–7 are reserved for special tokens. The SentencePiece model's vocabulary starts at ID 8. So ID 0–7 never appear in the core subword vocabulary.

**Why these tokens matter:**
- They provide **structural cues** that the model can learn to use during training
- They make answers **parseable** — you can extract `<conclusion>...</conclusion>` from output
- They support the **expert iteration** loop — the model can self-evaluate by checking its own conclusions

---

## HuggingFace Integration

### ReasoningLLMTokenizer

The `ReasoningLLMTokenizer` wraps SentencePiece into a HuggingFace-compatible interface:

```python
from src.tokenizer import load_tokenizer

tokenizer = load_tokenizer("tokenizer/tokenizer.model")

# Standard HuggingFace API
tokens = tokenizer.encode("Hello world")        # → [8, 187, 903, 5]
text = tokenizer.decode([8, 187, 903, 5])       # → "Hello world"
encoded = tokenizer("Hello world", return_tensors="pt")
```

The wrapper handles:
- Adding `<s>` (BOS) and `</s>` (EOS) tokens automatically
- Padding to a maximum length (with `<pad>` tokens)
- Truncation of overlong sequences
- Conversion between token IDs and text
- Batch encoding (multiple texts at once)

### Saving & Loading

```python
# Save tokenizer
tokenizer.save_pretrained("my_tokenizer_dir/")
# Creates: tokenizer.model, tokenizer_config.json, special_tokens_map.json

# Load tokenizer
from src.tokenizer import load_tokenizer
tokenizer = load_tokenizer("my_tokenizer_dir/tokenizer.model")
```

---

## Usage Patterns

### Basic Tokenization

```python
# Encode: text → IDs
ids = tokenizer.encode("The capital of France is Paris.")
# → [8, 42, 187, 903, 5, 1234, 567, 89, 5]

# Decode: IDs → text
text = tokenizer.decode(ids)
# → "The capital of France is Paris."
```

### Batch Tokenization

```python
# Encode multiple texts at once (with padding)
texts = [
    "Short text.",
    "This is a much longer piece of text that needs padding."
]
encoded = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

# encoded["input_ids"].shape      → torch.Size([2, 128])
# encoded["attention_mask"].shape → torch.Size([2, 128])
```

### Decoding

```python
# Skip special tokens (clean output)
clean_text = tokenizer.decode(ids, skip_special_tokens=True)

# Keep special tokens (for debugging)
full_text = tokenizer.decode(ids, skip_special_tokens=False)
```

---

## Vocabulary Analysis

### Vocabulary Size Considerations

The vocabulary size directly affects model size:

| Vocab Size | Embedding Params (138M model) | % of Total Params |
|-----------|------------------------------|-------------------|
| 8,000 | 8000 × 768 = 6.1M | 4.4% |
| 16,000 | 16000 × 768 = 12.3M | 8.9% |
| 32,000 | 32000 × 768 = 24.6M | 17.8% |
| 50,000 | 50000 × 768 = 38.4M | 27.8% |

**The project uses 16,000 tokens** as a balance between coverage and model size. This is similar to Llama 3's 128k vocabulary scaled down proportionally.

**Compression ratio:** The tokenizer typically compresses English text at ~4:1 (4 characters per token on average).

### Inspecting the Vocabulary

```python
from src.tokenizer import load_tokenizer
tokenizer = load_tokenizer("tokenizer/tokenizer.model")

# Get vocabulary as dict
vocab = tokenizer.get_vocab()

# Most common tokens
sorted(vocab.items(), key=lambda x: x[1])[:20]

# Find a token's ID
tokenizer.token_to_id("transformer")  # → 8921

# Find a token by ID
tokenizer.id_to_token(8921)           # → "transformer"
```

---

## Troubleshooting

| Problem | Cause | Solution |
|---------|-------|----------|
| **Unknown token `<unk>` appears** | Character not in vocab | Ensure `character_coverage` is high enough (0.9995+) |
| **Tokenizer file not found** | Wrong path | Check `tokenizer/tokenizer.model` exists |
| **Mismatched special tokens** | Old tokenizer with new model | Re-train tokenizer or update `special_tokens_map.json` |
| **Slow encoding** | Batch size too small | Use `padding=True` with reasonable batch size |
| **Chinese/Japanese not tokenizing** | Pre-tokeniser stripping characters | Unigram shouldn't have this issue; check `character_coverage` |
| **Reasoning tokens not in vocab** | Tokens not added after training | Run `tokenizer.add_tokens([...])` with reasoning tokens |

---

## See Also
- [Dataset Pipeline](DATASET_PIPELINE.md) — how tokenized data flows through the pipeline
- [Training Guide](TRAINING_GUIDE.md) — tokenization in the training loop
- [Inference Guide](INFERENCE_GUIDE.md) — tokenization during generation
- [Architecture Overview](../ARCHITECTURE.md) — how embeddings use the vocabulary