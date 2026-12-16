# Troubleshooting Guide

> **Common issues encountered when training, running, or deploying the Deep Reasoning LLM, with concrete fixes based on actual experience.**

## Installation

### Error: "CUDA not available" or "No GPU found"

The model works on CPU, CUDA, and MPS (Apple Silicon). If PyTorch can't find your GPU:

```bash
# Check what's available
python -c "import torch; print(torch.cuda.is_available(), torch.backends.mps.is_available())"

# Install CUDA 11.8 build explicitly
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For Apple Silicon (M1/M2/M3)
pip install torch --index-url https://download.pytorch.org/whl/mps
```

### Error: "Module 'reasoning_llm' not registered"

The model must be registered with HuggingFace's `AutoModel` registry before loading. If you get this error after a fresh install:

```python
# Register explicitly before loading
from src.model.model import ReasoningLLMForCausalLM
from src.model.config import ReasoningLLMConfig
# Now AutoModel can find it
```

### Error: "Tokenizer files not found"

The tokenizer model files (`.model`, `.vocab`) are gitignored. You need to train or restore them:

```bash
# Train a new tokenizer
python scripts/train_tokenizer.py --input data/raw/train_text.txt --vocab_size 16000

# Or download a pretrained one from HuggingFace
python -c "
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('Xenova/gpt-4')
tok.save_pretrained('tokenizer/')
"
```

## Training

### Loss is NaN after a few steps

Common causes and their fixes:

| Cause | Symptoms | Fix |
|-------|----------|-----|
| Learning rate too high | NaN appears at step 10-50 | Reduce `lr` by 10× (try 1e-4) |
| FP16 gradient overflow | NaN only in AMP mode | Increase `GradScaler.init_scale` to 2^16 |
| Corrupted training data | NaN at specific batches | Run `validate_loss.py` on your data |
| Weight init too large | NaN from step 0 | Reduce `init_std` to 0.02 |
| Sequence too long | NaN at long positions | Check positional embeddings handle seq length |

### Out of Memory (OOM)

The model is designed to be memory-efficient, but large configs can still exhaust VRAM:

1. **Reduce batch size** — halve it until it fits
2. **Use GQA** — already enabled by default (3:1 ratio saves 66% attention memory)
3. **Enable mixed precision** — `--fp16` flag halves activation memory
4. **Reduce sequence length** — `config.max_seq_len = 256` for testing
5. **Use gradient checkpointing** — trades compute for memory
6. **CPU offloading** — `--offload` moves optimizer states to CPU

### Training is extremely slow on CPU

The model uses Flash Attention 2 by default (via `F.scaled_dot_product_attention`), which requires CUDA. On CPU:

```bash
# Add this flag to force memory-efficient attention fallback
export SDPA_BACKEND="math"  # Slower but compatible
```

Or switch to the tiny config for quick testing:

```bash
python scripts/train.py --config configs/test_config.yaml
```

### Loss not decreasing

- **LR too low** — try `--lr 3e-4` (AdamW default range)
- **Data too small** — need at least 1K examples per 10M parameters
- **Warmup too short** — increase warmup steps to 10% of total
- **Weight decay too high** — keep at 0.1 or lower for small models

## Inference

### Slow generation

Generation speed depends on sequence length and batch size:

| Issue | Solution |
|-------|----------|
| No KV cache | Ensure `past_key_values` is passed (default in `generate()`) |
| Too many new tokens | Reduce `max_new_tokens` |
| CPU inference | Use `--device cuda` or `--device mps` |
| Large batch | Keep batch=1 for interactive use |
| Flash Attention not used | Verify PyTorch ≥ 2.0 with CUDA |

### Garbage output (random tokens)

If the model outputs meaningless text:

- **Untrained model** — the model is randomly initialized until you train it
- **Wrong tokenizer** — ensure the tokenizer matches training
- **Temperature too high** — reduce to 0.7 or lower
- **Missing `eos_token_id`** — generation may loop forever without it
- **Context too short** — model was trained on seq=512; longer inputs may break

### "Past key values" shape mismatch

If loading a checkpoint trained with a different config:

```python
# The KV cache shape depends on n_layer, n_head, n_kv_head
# You cannot load a 12-layer checkpoint into a 24-layer model
```

## Known Code Issues

These are minor bugs in the current codebase that will be fixed in future commits:

| Issue | File | Workaround |
|-------|------|------------|
| `force_cleanup` uses dict `.get()` on argparse namespace | `src/training/trainer.py` | Use `getattr(args, 'force_cleanup', False)` instead |
| Duplicate `Dataset` import | `scripts/train_expert_iteration.py` | Remove the second `Dataset` from the import line |
| Placeholder author in setup.py | `setup.py` | Not blocking — update before publishing to PyPI |

## Environment

### Reproducible environment

```bash
# From the repo root
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu118  # or cpu, or mps
```

**Python ≥ 3.10** and **PyTorch ≥ 2.0** required for Flash Attention 2 support.

---

*If your issue isn't listed here, open a GitHub issue with the full error message, your config, and training command.*