# Expert Iteration Training

This document describes the expert iteration training setup — a self-improvement loop where the model generates its own training data, filters by quality, and retrains on the best samples.

> **Caution:** The training pipeline is sensitive. Only modify parameters (hidden size, layers, attention heads) if you understand their impact on convergence.

---

## Configuration

### Training Mode

| Setting | Value |
|---------|-------|
| Expert iteration | **Enabled** |
| Initial mode | Dataset comparison (first 100 steps) |
| Auto-switch | Automatic mode at step 100 |
| Samples per question | 6 |
| Top samples kept | 3 (50% filter rate) |
| Similarity threshold | 0.4 (40% word overlap) |

### Training Parameters

| Parameter | Value |
|-----------|-------|
| Max steps | 200 (test run) |
| Batch size | 8 |
| Learning rate | 3e-4 |
| Mode switch step | 100 |

### Dataset

- **Path:** `data/train/train.jsonl`
- **Format:** Questions with `thinking` reasoning blocks
- **Auto-export:** Best samples written back to dataset for next iteration

---

## Three-Phase Training

### Phase 1 — Dataset Comparison (Steps 0–100)

- Train on curated, human-written examples
- Establish baseline loss and reasoning quality
- Build a reference distribution for self-evaluation

### Phase 2 — Self-Generation (Step 100+)

- Model generates 6 candidate answers per question
- Each answer includes a `thinking` reasoning trace
- Top 3 answers (by verifier score) are kept

### Phase 3 — Iterative Refinement

- Kept samples are added to the training set
- Model retrains on its own best outputs
- Quality improves with each iteration

---

## How It Works

```
Question → Model generates 6 samples
                      │
                      ▼
         Verifier scores each sample
                      │
                      ▼
         Top 3 (by score + diversity)
                      │
                      ▼
         Added to training set
                      │
                      ▼
         Model retrains on expanded set
                      │
                      ▼
                      ──→ Repeat
```

The similarity threshold (0.4) prevents the model from keeping near-identical samples, ensuring training diversity.

## Running Expert Iteration

```bash
python3 scripts/train_expert_iteration.py --preset base
```

## Monitoring

Validation loss is computed every 50 steps. The moving average loss and validation loss should track closely — a growing divergence indicates overfitting or mode collapse.

## Related

- [ARCHITECTURE.md](./ARCHITECTURE.md) — model architecture reference
- [SCALING_GUIDE.md](./SCALING_GUIDE.md) — parameter scaling and VRAM requirements