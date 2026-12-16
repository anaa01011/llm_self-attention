# Changelog

All notable changes to the LLM Self-Attention project.

---

## [Unreleased]

### Added
- Full project documentation suite (ARCHITECTURE.md, CHANGELOG.md)
- Professional rewrite of QUICKSTART.md, EXPERT_ITERATION_READY.md, GQA_FLASH_ATTENTION_UPGRADE.md
- MIT LICENSE file
- OPEN_SOURCE.md with community contribution guidelines
- SCALING_GUIDE.md for 138M → 2.7B parameter presets

### Removed
- `get-pip.py` (2.2 MB — unrelated installer)
- `.omnius/` and `.omnius-tool-dev/` hidden directories
- `data/train/train.jsonl.bak` and `data/eval/eval.jsonl.bak` backup files

### Fixed
- README.md — resolved merge conflict, restored full architecture documentation
- Corrected typos across docs ("modal" → "model", "archeture" → "architecture")

---

## [0.2.0] — Expert Iteration Training

### Added
- Expert iteration training pipeline with dataset comparison mode (steps 0–100)
- Automatic mode switching at step 100
- Self-generated sample ranking (6 samples/question → top 3 kept)
- Cosine learning rate scheduler
- Moving average loss tracking with validation every 50 steps

### Changed
- Architecture upgraded from vanilla MHA to GQA + Flash Attention 2
- KV-cache optimization for inference

### Fixed
- `.gitignore` to properly track `data/` and `src/data/`
- Training/eval dataset module integration

---

## [0.1.0] — Initial Training

### Added
- First randomization batch training — 25k steps, batch size 8
- 512-token attention context window
- Moving average loss convergence at ~1.08
- Million-token attendance with cosine scheduler
- Validation loss tracking per 50 steps

### Architecture
- Transformer with Grouped-Query Attention (GQA)
- Rotary Position Embeddings (RoPE)
- SwiGLU activation
- Pre-LayerNorm
- Causal masking
- SentencePiece Unigram tokenizer (vocab size 50,000)