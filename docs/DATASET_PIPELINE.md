# Dataset Pipeline — Deep Reasoning LLM

> **Complete reference for data loading, preprocessing, mixing, and quality filtering.**  
> Source: `src/data/dataset.py` | Script: `scripts/prepare_sample_data.py`

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [ReasoningDataset](#reasoningdataset)
  - [Supported Formats](#supported-formats)
  - [Reasoning Formatting](#reasoning-formatting)
  - [Tokenization & Labels](#tokenization--labels)
- [MixedDataset](#mixeddataset)
  - [Weighted Sampling](#weighted-sampling)
  - [Use Cases](#use-cases)
- [DataLoader Factory](#dataloader-factory)
- [Data Format Reference](#data-format-reference)
  - [JSONL (Primary)](#jsonl-primary)
  - [Plain Text](#plain-text)
  - [HuggingFace Datasets](#huggingface-datasets)
- [Sample Data Generator](#sample-data-generator)
- [Configuration Reference](#configuration-reference)
- [Performance Tuning](#performance-tuning)
- [Advanced: Custom Data Sources](#advanced-custom-data-sources)

---

## Architecture Overview

```
Raw Data Files                         Tokenized Batches
    │                                        ▲
    ▼                                        │
┌─────────────┐     ┌──────────────┐     ┌──────────┐
│  train.jsonl │────▶│ Reasoning    │────▶│ DataLoader│───▶ Model
│  eval.jsonl  │────▶│ Dataset      │     │          │
│  data/*.txt  │────▶│              │     └──────────┘
└─────────────┘     └──────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │ MixedDataset │ (optional — combine multiple sources)
                    └──────────────┘
```

The pipeline is designed for **simplicity and correctness** — no streaming, no memory mapping, no distributed sharding. All data is loaded into memory at construction time. This works well for datasets up to ~1M examples (roughly 500 MB of tokenized data).

---

## ReasoningDataset

**File:** `src/data/dataset.py` → `ReasoningDataset`

The core dataset class. Takes raw data files, a tokenizer, and produces `input_ids`, `attention_mask`, and `labels` tensors ready for causal language modeling.

### Constructor

```python
dataset = ReasoningDataset(
    data_path="data/train",           # File or directory
    tokenizer=tokenizer,              # HuggingFace tokenizer
    max_length=512,                   # Max sequence length (truncation)
    data_type="jsonl",                # jsonl, txt, or hf
    include_reasoning=True,           # Add reasoning token markers
)
```

### Supported Formats

| `data_type` | Extension | Loader | Best For |
|-------------|-----------|--------|----------|
| `"jsonl"` | `.jsonl` | JSON per line | Structured reasoning data (question + reasoning + answer) |
| `"txt"` | `.txt` | Split on `\n\n` | Raw text, books, code dumps |
| `"hf"` | (any) | HuggingFace `datasets.load_dataset` | Existing HF datasets |

#### Format 1: JSONL (Default)

Each line is a JSON object. The dataset looks for specific fields in this priority order:

```jsonl
{"question": "What is 2+2?", "reasoning": "Adding 2 and 2 gives 4.", "answer": "4"}
{"text": "Plain text example without structured fields."}
{"input": "Translate to French: Hello", "output": "Bonjour"}
{"content": "Another fallback field name", "answer": "42"}
{"instruction": "Solve the equation", "output": "x = 5"}
```

**Field priority for formatting:**
1. `reasoning` + `answer` → chain-of-thought format (with ` question` field if present)
2. `text` → plain text
3. `input` + `output` → instruction format
4. `content`, `prompt`, `instruction` → fallback

#### Format 2: Plain Text (`.txt`)

Files are read entirely and split on double newlines (`\n\n`). Each chunk must be ≥50 characters to be included:

```
This is the first document.
It can span multiple paragraphs.

This is the second document.
Separated by a blank line.
```

#### Format 3: HuggingFace (`hf:` prefix)

```python
dataset = ReasoningDataset(
    data_path="openwebtext",  # HF dataset name
    tokenizer=tokenizer,
    data_type="hf",
)
```

Uses `datasets.load_dataset(data_path)` and loads the `train` split.

### Reasoning Formatting

When `include_reasoning=True` and the data has `reasoning`/`answer` fields, the dataset formats examples with special tokens:

```
If a train travels at 60 mph for 2.5 hours, how far does it travel?
 thinkingTo find distance, use formula: distance = speed × time.
60 mph × 2.5 hours = 150 miles.
 response
<conclusion>The train travels 150 miles.</conclusion>
```

This structure teaches the model to:
1. **Separate reasoning from answering** — the ` thinking`/` response` tokens act as delimiters
2. **Output structured conclusions** — the `<conclusion>` tag makes answers extractable
3. **Chain multiple reasoning steps** — `<step>` tokens can separate intermediate steps

The special tokens match what the tokenizer was trained on (IDs 4–7 in the SentencePiece model):

| Token | ID | Role |
|-------|----|------|
| ` thinking` | 4 | Begin reasoning chain |
| ` response` | 5 | End reasoning / begin answer |
| `<step>` | 6 | Reasoning step marker |
| `<conclusion>` | 7 | Final answer wrapper |

### Tokenization & Labels

For each example, `__getitem__` returns:

```python
{
    "input_ids":       torch.Tensor(shape=[max_length])  # Token IDs
    "attention_mask":  torch.Tensor(shape=[max_length])  # 1 = real token, 0 = padding
    "labels":          torch.Tensor(shape=[max_length])  # Same as input_ids, but -100 for padding
}
```

**Label masking:** Padding positions are set to `-100`, which PyTorch's `CrossEntropyLoss` ignores. This means the model is only evaluated on real tokens.

**Truncation:** Sequences longer than `max_length` are truncated. No sliding window — if your data is highly variable in length, consider splitting long examples into chunks during preprocessing.

---

## MixedDataset

**File:** `src/data/dataset.py` → `MixedDataset`

Combines multiple datasets with configurable sampling weights. Useful for mixing reasoning data with code, general text, or domain-specific corpora.

### Constructor

```python
mixed = MixedDataset(
    datasets=[reasoning_data, code_data, general_text],
    weights=[0.5, 0.3, 0.2],       # Must sum to 1.0
    size=100000                      # Total dataset size
)
```

### How It Works

The `MixedDataset` pre-computes a list of `(dataset_index, example_index)` pairs by sampling from the weighted distribution:

```python
# For each position in the dataset:
# 1. Pick a dataset according to weights
# 2. Pick a random example from that dataset
indices = [(dataset_0, example_42), (dataset_1, example_7), ...]
```

This means:
- **Memory-efficient** — doesn't duplicate data; stores only index pairs
- **Correct weighting** — rare datasets get their fair share of representation
- **Deterministic with seed** — reproducibility via `set_seed()`

### Use Cases

| Mix | Weights | Best For |
|-----|---------|----------|
| Reasoning + Code | 0.5 / 0.5 | Math + programming reasoning |
| Reasoning + Text + Code | 0.4 / 0.4 / 0.2 | General-purpose reasoning |
| Instruction + Reasoning | 0.7 / 0.3 | Following instructions with reasoning |
| Domain-specific boost | 0.6 / 0.4 | Focusing on one domain + general data |

---

## DataLoader Factory

**File:** `src/data/dataset.py` → `create_dataloader`

A convenience wrapper around PyTorch's `DataLoader` with sensible defaults:

```python
dataloader = create_dataloader(
    dataset=train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
)
```

**Key features:**
- `pin_memory` is automatically disabled for non-CUDA devices (MPS, CPU)
- `drop_last=True` — drops the last incomplete batch (prevents batch-size mismatch in gradient accumulation)
- `num_workers=0` recommended for MPS (multiprocessing + MPS can hang)

### num_workers Guidelines

| Device | Recommended `num_workers` | Reason |
|--------|--------------------------|--------|
| CUDA GPU | 4–8 | Parallel data loading overlaps with GPU compute |
| MPS (Apple Silicon) | 0 | MPS + multiprocessing = hangs |
| CPU | 2–4 | Limited benefit beyond 4 |

---

## Data Format Reference

### JSONL (Primary)

The recommended format. Each line is a complete JSON object.

**Minimal example:**
```jsonl
{"text": "The capital of France is Paris."}
```

**Reasoning example:**
```jsonl
{"question": "A rectangle has length 10 and width 5. What is its area?", "reasoning": "Area = length × width = 10 × 5 = 50.", "answer": "50 square units"}
```

**Multi-turn reasoning:**
```jsonl
{"question": "Solve for x: 3x + 7 = 22", "reasoning": "Step 1: Subtract 7 from both sides: 3x = 15. Step 2: Divide both sides by 3: x = 5.", "answer": "x = 5", "steps": ["3x + 7 - 7 = 22 - 7", "3x = 15", "x = 5"]}
```

### Plain Text

Simple, no structure. Best for pretraining data.

```
Quantum mechanics describes the behavior of matter at atomic scales.
It differs fundamentally from classical mechanics.

The transformer architecture was introduced in "Attention is All You Need" (Vaswani et al., 2017).
It has since become the foundation of modern NLP.
```

### HuggingFace Datasets

```python
# Load any HF dataset
dataset = ReasoningDataset(
    data_path="wikitext",  # HF dataset identifier
    tokenizer=tokenizer,
    data_type="hf",
)
```

The `train` split is used automatically. You can also load subsets:
```python
# In dataset.py, add to _load_data:
dataset = load_dataset(data_path, split="train[:1000]")
```

---

## Sample Data Generator

**Script:** `scripts/prepare_sample_data.py`

Generates 150+ curated reasoning examples covering:

| Category | Examples | Skills Tested |
|----------|----------|---------------|
| **Math** | Arithmetic, algebra, geometry, word problems | Numerical reasoning, formula application |
| **Logic** | Syllogisms, deductions, puzzles | Step-by-step logical inference |
| **Code** | Algorithm design, debugging, output prediction | Computational thinking |
| **Science** | Physics, chemistry, biology | Domain knowledge + reasoning |
| **Everyday** | Shopping, scheduling, cooking | Practical applied reasoning |

### Example Generation Pattern

Each example follows this template:

```python
{
    "question": "If a train travels at 60 mph for 2.5 hours, how far does it travel?",
    "reasoning": "To find distance, use the formula: distance = speed × time. "
                 "The speed is 60 mph and time is 2.5 hours. "
                 "So distance = 60 × 2.5 = 150 miles.",
    "answer": "The train travels 150 miles."
}
```

### Usage

```bash
# Generate default 150+ examples
python scripts/prepare_sample_data.py

# Custom counts
python scripts/prepare_sample_data.py --train 500 --eval 100
```

---

## Configuration Reference

From `configs/base_config.yaml`:

```yaml
data:
  # Paths
  train_data_path: "data/train"
  eval_data_path: "data/eval"

  # Processing
  num_workers: 0                    # 0 = main process (safe for MPS)
  preprocessing_num_workers: 8      # For tokenizer training
  max_seq_length: 512               # Max tokens per example

  # Data mixing weights (for MixedDataset)
  reasoning_data_weight: 0.5        # Chain-of-thought data
  general_data_weight: 0.3          # General text
  code_data_weight: 0.2             # Code for logical reasoning

  # Quality filtering
  min_text_length: 50               # Skip examples shorter than this
  max_text_length: 100000           # Skip examples longer than this
```

---

## Performance Tuning

### Memory Considerations

| Dataset Size | Memory (un-tokenized) | Memory (tokenized, FP32) |
|-------------|----------------------|-------------------------|
| 10k examples | ~5 MB | ~20 MB |
| 100k examples | ~50 MB | ~200 MB |
| 1M examples | ~500 MB | ~2 GB |

> **Note:** The dataset stores tokenized data in Python lists. For 1M+ examples, consider implementing a memory-mapped or streaming dataset.

### Bottleneck Analysis

```
Time per batch breakdown:
├── Data loading (num_workers=0): 15–30 ms
├── Tokenization (already done): 0 ms
├── CPU → GPU transfer: 1–5 ms
└── Forward/backward pass: 100–500 ms
```

Data loading is rarely the bottleneck unless `num_workers=0` and batch size is very small. For large-scale training, increasing `num_workers` to 4–8 on CUDA can overlap I/O with computation.

### Profiling Your Pipeline

```python
from torch.utils.data import DataLoader
import time

dataloader = create_dataloader(dataset, batch_size=8, num_workers=4)
start = time.time()
for i, batch in enumerate(dataloader):
    if i >= 100:
        break
    _ = batch["input_ids"]  # Simulate usage
elapsed = time.time() - start
print(f"100 batches in {elapsed:.2f}s = {elapsed/100*1000:.1f}ms per batch")
```

---

## Advanced: Custom Data Sources

### Adding a New Format

To add support for, say, CSV or Parquet:

1. **Add a new `elif` in `ReasoningDataset._load_data`:**
```python
elif data_type == "csv":
    import pandas as pd
    df = pd.read_csv(data_path)
    for _, row in df.iterrows():
        examples.append(row.to_dict())
```

2. **Update `_format_reasoning_example`** if the CSV columns differ from the standard fields.

### Streaming for Large Datasets

For datasets too large for memory, replace `ReasoningDataset` with a streaming version:

```python
class StreamingReasoningDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length):
        self.file = open(data_path, 'r')
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.buffer = []

    def __getitem__(self, idx):
        # Read and tokenize on-the-fly
        while len(self.buffer) <= idx:
            line = self.file.readline()
            if not line:
                self.file.seek(0)  # Loop
                line = self.file.readline()
            self.buffer.append(self._process_line(line))
        return self.buffer[idx]
```

> **Caveat:** Streaming datasets don't support shuffling without a large buffer. Consider using `IterableDataset` and `DataLoader` with `shuffle=False` and a shuffle buffer inside the dataset.

### Data Augmentation for Reasoning

For small reasoning datasets, augment by:

1. **Paraphrasing questions** — use a language model to rephrase without changing the answer
2. **Numerical variation** — change numbers in math problems, recompute the answer
3. **Step shuffling** — reorder reasoning steps (if using step-by-step format)
4. **Noise injection** — add irrelevant information to test robustness

---

## See Also
- [Training Guide](TRAINING_GUIDE.md) — how datasets connect to the training loop
- [Tokenization](TOKENIZATION.md) — how the tokenizer prepares data for the pipeline
- [Architecture Overview](../ARCHITECTURE.md) — model architecture that consumes the data
- [Quickstart](../QUICKSTART.md) — end-to-end data preparation example