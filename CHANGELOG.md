# Changelog — Deep Reasoning LLM

> All notable changes to this project, structured by phase.

---

## Phase 3: Documentation Suite (2026-12-16)

### Added
- **`docs/DATASET_PIPELINE.md`** — Full data pipeline reference: `ReasoningDataset`, `MixedDataset`, all data formats (JSONL/TXT/HF), DataLoader factory, performance tuning, custom data sources, streaming
- **`docs/TRAINING_GUIDE.md`** — Complete training lifecycle: batch size & gradient accumulation, LR schedules, optimizer tuning, mixed precision, loss curve analysis, checkpointing, hardware-specific tuning (CUDA/MPS/CPU), troubleshooting
- **`docs/INFERENCE_GUIDE.md`** — Interactive mode, batch generation, temperature/top-K/top-P sampling, chain-of-thought prompting, KV caching, programmatic API, Flask serving
- **`docs/TOKENIZATION.md`** — Unigram algorithm (with mathematical formulation), BPE/WordPiece comparison, special tokens, HuggingFace integration, vocabulary analysis
- **`docs/CONTRIBUTING.md`** — Architecture contributions (MoE, attention variants), training enhancements, dataset contributions, evaluation benchmarks, PR guidelines

### Rewritten (major expansions)
- **`ARCHITECTURE.md`** — 4.8 KB → 19.2 KB: Full transformer block flow diagram, GQA multi-head math, RoPE frequency derivation, complete parameter budget breakdown, full config reference table
- **`QUICKSTART.md`** — 2.4 KB → 8.9 KB: Complete 10-minute walkthrough with hardware-specific configs (CUDA, MPS, CPU), smoke test, data preparation, expert iteration activation
- **`EXPERT_ITERATION_READY.md`** — 2.8 KB → 17.3 KB: Code walkthroughs for each training phase, verification modes (smoke/quality/benchmark), quality metrics (BLEU, Perplexity, Self-BLEU), phase transitions, performance analysis
- **`GQA_FLASH_ATTENTION_UPGRADE.md`** — 2.6 KB → 9.6 KB: Before/after code comparison, memory benchmarks by batch size, speed benchmarks by sequence length, validation results (exact match, speed, quality)
- **`SCALING_GUIDE.md`** — 13.7 KB → 10.2 KB: Streamlined with VRAM deep-dive, hardware comparison table, per-component parameter breakdown, full 1.3B/2.7B presets
- **`OPEN_SOURCE.md`** — 2.4 KB → 8.0 KB: FAQ section, community resources, "What's Included" table, development roadmap

### Added
- **`ABOUT_THE_CREATOR.md`** — Project origin, author background (Physics + Math + CS), philosophy ("build from first principles"), multi-domain foundation, road ahead

### Changed
- Cross-references between all documentation files (every file links to related docs)
- All docs now have consistent table of contents, typography, and code formatting
- All docs now use unified terminology ("ReasoningLLM", "GQA", "RoPE", "SwiGLU")

---

## Phase 2: Expert Iteration & Scaling (2026-12-16)

### Added
- **Self-improving training loop** (`ExpertIterationTrainer`) — interleaves generation, filtering, and training
- **GQA + Flash Attention 2 upgrade** — Grouped Query Attention (8 KV heads, 32 query heads) with memory-efficient flash kernels
- **Scaling presets** — 138M, 350M, 760M, 1.3B, 2.7B with config files
- **Mixed precision support** — BF16 (Ampere+), FP16 (Turing), FP32 fallback (MPS/CPU)

### Changed
- Refactored training loop into reusable `trainer.py` with config-driven parameters
- Optimized data loading with `num_workers`, `pin_memory`, and MPS-safe defaults

---

## Phase 1: Initial Training (2026-02-16)

### Added
- Full transformer implementation with RoPE, SwiGLU, Pre-LayerNorm
- Unigram tokenizer (16,384 vocab) trained from scratch
- Reasoning dataset pipeline (`ReasoningDataset`, `MixedDataset`)
- Basic training loop with AdamW, cosine decay, gradient clipping
- Sample data generator (150+ reasoning examples)
- Checkpointing with local save + HuggingFace Hub upload
- TensorBoard logging

### Changed
- Cleaned up data directory structure (`data/train/`, `data/eval/`)
- Removed stale backup files and temporary artifacts
- Fixed tokenizer special token alignment (thinking/response/step/conclusion)

---

## Known Issues

- **`git push` blocked** — remote URL uses expired GitHub token; needs `git remote set-url origin` with fresh token or SSH
- **MPS multiprocessing** — `num_workers` must be 0 on Apple Silicon; MPS + DataLoader workers hangs
- **Multi-GPU** — DDP/FSDP not yet implemented; single-GPU training only