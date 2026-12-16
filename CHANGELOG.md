# Changelog

> All notable changes to the LLM Self-Attention project.

---

## [0.3.0] — 2026-12-16: Comprehensive Documentation Suite

### Added

#### New Documentation Files (6 new docs)
- **`docs/DATASET_PIPELINE.md`** (14.6 KB) — Complete data pipeline reference: `ReasoningDataset`, `MixedDataset`, DataLoader factory, all supported formats (JSONL, TXT, HF), sample data generator, configuration reference, performance tuning, and advanced custom sources.
- **`docs/TRAINING_GUIDE.md`** (20.6 KB) — Full training guide: lifecycle, smoke test, batch size deep-dive, LR schedules, optimizer settings, mixed precision, checkpointing strategy, TensorBoard/WandB monitoring, loss curve analysis, hardware-specific tuning for CUDA/MPS/CPU, and troubleshooting.
- **`docs/INFERENCE_GUIDE.md`** (15.0 KB) — Complete inference reference: interactive mode, batch generation, sampling strategies (temperature, top-K, top-P, combined), generation parameters table, chain-of-thought prompting, KV caching, batch inference, programmatic API, Flask serving, and troubleshooting.
- **`docs/TOKENIZATION.md`** (14.3 KB) — Tokenizer deep-dive: Unigram algorithm explanation with maths, comparison to BPE/WordPiece, training parameters, special tokens (standard + reasoning), HuggingFace integration, vocabulary analysis, and troubleshooting.
- **`docs/CONTRIBUTING.md`** (11.4 KB) — Contribution guide: philosophy, code of conduct, development workflow, contribution areas (architecture, training, data, evaluation, documentation, inference), PR guidelines, testing standards, and documentation style guide.

#### Major Document Upgrades (4 rewrites)
- **`ARCHITECTURE.md`** (19.2 KB, +14.4 KB) — Complete rewrite: end-to-end transformer block flow, mathematical formulation of GQA with memory savings table, RoPE frequency computation, SwiGLU vs ReLU vs GELU comparison, Pre-Norm rationale, Flash Attention 2 memory comparison, causal masking, parameter budget breakdown, and full config reference.
- **`QUICKSTART.md`** (8.9 KB, +6.5 KB) — Expanded from bare-bones to a full walkthrough: installation, tokenizer training, data preparation (3 options), smoke test, full training with hardware-specific configs, generation examples, and next-steps roadmap.
- **`EXPERT_ITERATION_READY.md`** (17.3 KB, +14.6 KB) — Complete rewrite: self-improvement concept diagram, architecture overview, 4-step loop with code walkthroughs, verification system (dataset mode, automatic mode, math verifier, score normalisation), quality metrics, phase transition explanation, temperature scheduling, performance analysis (speed impact, convergence comparison, data efficiency), advanced configuration, and troubleshooting.
- **`GQA_FLASH_ATTENTION_UPGRADE.md`** (11.5 KB, +9.0 KB) — Technical upgrade report: before/after comparison with code, KV cache size calculation, memory savings breakdown, generation speed benchmarks (prefill + decoding), numerical validation, and configuration options (MHA/GQA/MQA).

### Updated
- **`SCALING_GUIDE.md`** — Added VRAM deep-dive with parameter breakdown table by component and device, expanded preset table, hardware recommendations, performance expectations, and common pitfalls.
- **`OPEN_SOURCE.md`** — Restructured with FAQ section, community resources, and expanded "What's Included" table.
- **`CHANGELOG.md`** — This file, expanded to track all versions.

### Changed
- All documentation moved to a consistent format: table of contents, code examples, configuration reference, troubleshooting section.

### Removed
- `get-pip.py` (2.2 MB — unrelated pip installer)
- `.omnius/` and `.omnius-tool-dev/` hidden directories
- `data/train/train.jsonl.bak` and `data/eval/eval.jsonl.bak` backup files

---

## [0.2.0] — Expert Iteration Training

### Added
- Expert iteration training loop — generate → verify → filter → train
- Reasoning verifier with dataset and automatic modes
- Math verifier for numerical answer validation
- Training scripts: `train_expert_iteration.py`, `validate_loss.py`, `validate_gqa.py`
- Sample data generator (`prepare_sample_data.py`) with 150+ reasoning examples
- Loss curve validation with expected loss ranges per training phase
- Scaling presets (small → xxlarge, 138M → 2.7B) in `configs/scaling_presets.yaml`
- GQA validation script confirming numerical equivalence to MHA

### Changed
- Upgraded from MHA to GQA (3:1 ratio)
- Added Flash Attention 2 support with graceful fallback
- Refined RoPE implementation for better long-context extrapolation
- Improved tokenizer training pipeline with reasoning tokens

---

## [0.1.0] — Initial Release

### Added
- From-scratch transformer language model architecture
- Grouped-Query Attention (GQA) with repeat_interleave expansion
- Rotary Position Embeddings (RoPE) with configurable base frequency
- SwiGLU activation in feed-forward network
- Pre-LayerNorm for stable training
- Flash Attention 2 integration (optional)
- KV caching for efficient generation
- HuggingFace-compatible `PreTrainedModel` and `PretrainedConfig`
- SentencePiece Unigram tokenizer with reasoning special tokens
- Training pipeline with mixed precision, gradient accumulation, checkpointing
- Inference script with interactive mode and sampling strategies
- YAML-based configuration system
- Makefile for easy setup
- Documentation: `ARCHITECTURE.md`, `QUICKSTART.md`, `EXPERT_ITERATION_READY.md`, `GQA_FLASH_ATTENTION_UPGRADE.md`, `SCALING_GUIDE.md`, `OPEN_SOURCE.md`