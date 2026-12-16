# Contributing Guide — Deep Reasoning LLM

> **How to contribute architecture improvements, training data, evaluation benchmarks, and documentation.**  
> Philosophy: *"We all contribute to the architecture and make it one of the best. We train the model on our own datasets."*

---

## Table of Contents

- [Philosophy](#philosophy)
- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Workflow](#development-workflow)
- [Contribution Areas](#contribution-areas)
  - [Architecture Improvements](#1-architecture-improvements)
  - [Training Enhancements](#2-training-enhancements)
  - [Data & Datasets](#3-data--datasets)
  - [Evaluation & Benchmarks](#4-evaluation--benchmarks)
  - [Documentation & Education](#5-documentation--education)
  - [Inference Optimisation](#6-inference-optimisation)
- [Pull Request Guidelines](#pull-request-guidelines)
- [Testing](#testing)
- [Documentation Standards](#documentation-standards)

---

## Philosophy

This project is built on a simple principle:

> **We contribute to the architecture and make it one of the best. We train on our own datasets.**

This means:
- **Architecture contributions are valued above fine-tuning scripts** — improving attention, normalisation, or activation functions helps everyone
- **No dependency on pretrained weights** — every model trains from scratch on your data
- **Weight portability** — any community member's trained weights can be loaded and evaluated by anyone else
- **Transparency** — every line of code is visible, auditable, and improvable

---

## Code of Conduct

1. **Be respectful** — different skill levels and backgrounds are welcome
2. **Focus on architecture** — this is an architecture project, not a fine-tuning project
3. **Test your changes** — don't break the smoke test
4. **Document your work** — every contribution should include docs
5. **Share your trained weights** — the community benefits from shared checkpoints

---

## Getting Started

### 1. Fork and Clone

```bash
git clone https://github.com/YOUR_USERNAME/llm_self-attention
cd llm_self-attention
```

### 2. Set Up Environment

```bash
python -m venv venv
source venv/bin/activate
make install
```

### 3. Run the Smoke Test

```bash
python scripts/train.py --config configs/test_config.yaml
```

This should complete in ~30 seconds. If it fails, check your environment.

### 4. Create a Branch

```bash
git checkout -b feat/your-feature-name
```

---

## Development Workflow

```
1. Identify a problem or opportunity
        │
2. Discuss in Issues (optional but recommended)
        │
3. Implement the change
        │
4. Test: smoke test + unit tests
        │
5. Document: update relevant docs
        │
6. Submit Pull Request
        │
7. Address review feedback
        │
8. Merge!
```

---

## Contribution Areas

### 1. Architecture Improvements

The core transformer architecture is designed to be **modular and replaceable**. Here are the components that welcome contributions:

#### Attention Variants

| Component | File | Current | Could Be |
|-----------|------|---------|----------|
| Attention | `model.py` | GQA (3:1) | MLA (Multi-head Latent Attention), Sliding Window, Sparse Attention |
| Position encoding | `model.py` | RoPE | ALiBi, xPos, YaRN, NTK-aware RoPE |
| Activation | `model.py` | SwiGLU | GeGLU, ReGLU, Squared ReLU |
| Normalisation | `model.py` | Pre-LayerNorm | RMSNorm, LayerNorm, QKNorm |
| FFN | `model.py` | SwiGLU FFN | Mixture of Experts (MoE), Gated MoE |

**How to contribute an attention variant:**

```python
# 1. Create your attention class
class SlidingWindowAttention(nn.Module):
    """Attention with a fixed-size local window."""
    def __init__(self, config, window_size=512):
        ...

# 2. Add it to ReasoningLLMModel with a config flag
if config.attention_type == "sliding_window":
    self.attention = SlidingWindowAttention(config, window_size=512)
elif config.attention_type == "gqa":
    self.attention = GroupedQueryAttention(config)

# 3. Add the config option to base_config.yaml
```

#### MoE Layer (High-Impact Contribution)

Mixture of Experts replaces the dense FFN with multiple "expert" FFNs and a router that selects which experts to use per token:

```python
class MoELayer(nn.Module):
    def __init__(self, config, num_experts=8, top_k=2):
        self.experts = nn.ModuleList([SwiGLUFFN(config) for _ in range(num_experts)])
        self.router = nn.Linear(config.hidden_size, num_experts, bias=False)

    def forward(self, x):
        routing_weights = F.softmax(self.router(x), dim=-1)
        top_k_weights, top_k_indices = torch.topk(routing_weights, self.top_k, dim=-1)
        # Route tokens to selected experts only
        ...
```

This would let the model scale to much larger parameter counts without proportional compute.

### 2. Training Enhancements

| Enhancement | Current | Goal | Impact |
|-------------|---------|------|--------|
| Distributed training | Single GPU | DeepSpeed Zero-2/3, FSDP | Train >1B models |
| LR schedule | Cosine | WSD (warmup-stable-decay), cosine with restart | Better convergence |
| Optimizer | AdamW | AdamW with schedule-free, Lion, Sophia | Faster training |
| Gradient checkpointing | None | Activation checkpointing | Train larger models on less VRAM |
| Data parallelism | None | DDP, FSDP | Multi-GPU training |
| Curriculum learning | None | Easy → hard data ordering | Faster initial learning |

### 3. Data & Datasets

The project currently has 150+ curated reasoning examples. Contributions can:

- **Add more training data** — submit JSONL files with reasoning examples (math, code, science, logic)
- **Add dataset loaders** — support for new formats (Parquet, Arrow, TFRecord)
- **Add data augmentation** — paraphrasing, numerical variation, noise injection
- **Create data pipelines** — web scrapers for reasoning data, quality filters, deduplication tools
- **Contribute domain-specific datasets** — medical reasoning, legal reasoning, scientific reasoning

**Dataset format:**

```jsonl
{"question": "A rectangle has length 10 and width 5. What is its area?",
 "reasoning": "Area = length × width = 10 × 5 = 50 square units.",
 "answer": "50 square units"}
```

### 4. Evaluation & Benchmarks

Currently there's no standard evaluation pipeline. High-impact contributions:

| Benchmark | What it Tests | Implementation |
|-----------|--------------|----------------|
| **MMLU** | Multi-task language understanding | 57 subjects, multiple choice |
| **GSM8K** | Grade-school math reasoning | 8.5K math word problems |
| **HumanEval** | Code generation | 164 programming problems |
| **ARC** | Science reasoning | Grade-school science questions |
| **BigBench** | Diverse reasoning tasks | 204 tasks across many domains |

**Example evaluation script structure:**

```python
# scripts/evaluate.py
def evaluate_mmlu(model, tokenizer):
    """Evaluate on MMLU benchmark."""
    results = {}
    for subject in mmlu_subjects:
        accuracy = evaluate_subject(model, tokenizer, subject)
        results[subject] = accuracy
    return results

def evaluate_gsm8k(model, tokenizer):
    """Evaluate on GSM8K math reasoning."""
    correct = 0
    for question, answer in gsm8k_data:
        prediction = generate_answer(model, tokenizer, question)
        if extract_answer(prediction) == answer:
            correct += 1
    return correct / len(gsm8k_data)
```

### 5. Documentation & Education

- **Tutorials** — "Training your first reasoning model in 1 hour"
- **Architecture diagrams** — visual explanations of GQA, RoPE, SwiGLU
- **Jupyter notebooks** — interactive exploration of attention patterns
- **Video content** — animated explainers (see existing ones in README)
- **Blog posts** — technical deep dives into design decisions

### 6. Inference Optimisation

| Optimisation | Current | Target | Effort |
|-------------|---------|--------|--------|
| KV cache quantisation | None | INT8 KV cache | Medium |
| PagedAttention | None | vLLM-style paging | Hard |
| Speculative decoding | None | 2× faster generation | Hard |
| Continuous batching | None | Production server | Medium |
| ONNX/TensorRT export | None | 3× faster inference | Medium |
| Quantisation (AWQ/GPTQ) | None | 4-bit inference | Medium |

---

## Pull Request Guidelines

### PR Checklist

Before submitting:

- [ ] Code follows existing style (format with `black`)
- [ ] Smoke test passes (`python scripts/train.py --config configs/test_config.yaml`)
- [ ] New code is tested (unit tests or manual verification)
- [ ] Documentation is updated (docstrings, relevant .md files)
- [ ] Config changes are backward-compatible (or migration guide provided)
- [ ] No new dependencies without discussion

### PR Title Format

```
type(scope): brief description

Types: feat, fix, docs, refactor, test, perf, config
Scope: model, trainer, tokenizer, data, inference, docs

Examples:
  feat(model): add Mixture of Experts FFN
  fix(trainer): handle NaN loss with gradient checkpointing
  docs(data): add Parquet data loader example
  perf(inference): add KV cache INT8 quantisation
```

### PR Description Template

```markdown
## Summary
[1-2 sentences describing the change]

## Motivation
[Why this change is needed]

## Implementation
[Key design decisions and code structure]

## Testing
[How the change was tested]

## Performance Impact
[If applicable: speed, memory, quality metrics]

## Documentation
[Links to updated docs]

## Related Issues
[Closes #123, #456]
```

---

## Testing

### Smoke Test (30 seconds)

```bash
python scripts/train.py --config configs/test_config.yaml
```

This is the **minimum bar** — every PR must pass the smoke test.

### Unit Tests (coming soon)

We aim to add unit tests for:

```bash
# Core components
pytest tests/test_model.py -v
pytest tests/test_attention.py -v
pytest tests/test_tokenizer.py -v
pytest tests/test_dataset.py -v
pytest tests/test_trainer.py -v
```

### Manual Testing

For architecture changes, verify:

1. **Parameter count is as expected** — `model_summary(model)` should match the config
2. **Loss decreases** — run 100+ steps and verify loss trend
3. **Output is coherent** — generate text and verify basic quality
4. **No NaN/Inf** — check loss values throughout training

---

## Documentation Standards

### Code Docstrings

All public classes and methods should have Google-style docstrings:

```python
def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_length: int = 200,
    temperature: float = 0.7,
) -> List[str]:
    """
    Generate text using the model.

    Args:
        model: Trained model instance
        tokenizer: Tokenizer for encoding/decoding
        prompt: Input text to continue from
        max_length: Maximum tokens to generate
        temperature: Sampling temperature (0 = greedy)

    Returns:
        List of generated text strings

    Raises:
        ValueError: If model is not in eval mode
    """
```

### Documentation Files

Each `.md` file should have:

- **Table of Contents** at the top
- **Code examples** that can be copied and run
- **Configuration reference** for YAML settings
- **Troubleshooting section** for common issues

### README Updates

If your PR adds a feature, update the README:
- Add to the feature list
- Add to the table of contents
- Add a brief description in the relevant section

---

*The architecture is open source. The community drives it forward. Everyone benefits.*