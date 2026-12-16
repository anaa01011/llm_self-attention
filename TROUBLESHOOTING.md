# Troubleshooting Guide

> **Lorem ipsum dolor sit amet, consectetur adipiscing elit.** Common issues and their solutions.

## Installation

### Error: "CUDA not available"

Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.

```bash
# Ut enim ad minim veniam
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### Error: "Flash Attention 2 not found"

Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur.

```bash
pip install flash-attn --no-build-isolation
```

## Training

### Loss is NaN

Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.

| Cause | Fix |
|-------|-----|
| Learning rate too high | Reduce by 10x |
| Mixed precision overflow | Increase `grad_scaler.init_scale` |
| Data corruption | Validate input tokens |
| Weight initialization | Use smaller std |

### Out of Memory (OOM)

Sed ut perspiciatis unde omnis iste natus error sit voluptatem accusantium doloremque laudantium:

1. Reduce batch size
2. Enable gradient checkpointing
3. Use GQA (already enabled)
4. Reduce sequence length
5. Use CPU offloading

## Inference

### Slow generation

Nemo enim ipsam voluptatem quia voluptas sit aspernatur aut odit aut fugit:

- Enable KV cache (`past_key_values`)
- Reduce `max_new_tokens`
- Use Flash Attention 2
- Batch multiple prompts

### Garbage output

At vero eos et accusamus et iusto odio dignissimos ducimus qui blanditiis praesentium voluptatum deleniti atque corrupti quos dolores et quas molestias excepturi sint occaecati cupiditate non provident.

---

*Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.*