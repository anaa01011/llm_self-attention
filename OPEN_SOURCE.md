# Open Source — LLM Self-Attention Architecture

> **This architecture is fully open source — contribute, train on your own data, and share your weights.**

---

## Table of Contents

- [License](#license)
- [Why Open Source?](#why-open-source)
- [What's Included](#whats-included)
- [How to Contribute](#how-to-contribute)
- [Sharing Trained Weights](#sharing-trained-weights)
- [Community Resources](#community-resources)
- [Frequently Asked Questions](#frequently-asked-questions)

---

## License

This project is released under the **MIT License** — see the [LICENSE](./LICENSE) file for details.

**In plain language:** You can use, modify, distribute, and sell this code. You must include the original copyright notice. No warranty is provided.

---

## Why Open Source?

### 1. Community-Driven Innovation

Contributions from developers worldwide make the architecture stronger. Every improvement — whether it's a better attention mechanism, a faster kernel, or a more efficient training loop — benefits everyone who uses this project.

### 2. Transparency

Every line of code is visible, auditable, and improvable. There are no black boxes, no hidden weights, no proprietary components. Researchers can inspect, understand, and build upon every decision.

### 3. Accessibility

Anyone can train, fine-tune, and deploy their own reasoning model on their own data — without needing permission, without paying API fees, and without sending data to third parties.

### 4. No Lock-In

No proprietary weights, no black boxes, no vendor dependency. Your trained model is yours. You can export it, share it, or deploy it anywhere that runs PyTorch.

### 5. Reproducibility

Because the code, architecture, and training procedure are fully open, any result can be reproduced by anyone with compatible hardware. This is essential for scientific progress.

---

## What's Included

| Component | Status | Description |
|-----------|--------|-------------|
| **Grouped-Query Attention (GQA)** | ✅ Implemented | 3:1 ratio — 12 query heads, 4 KV heads (Llama 3 style) |
| **Flash Attention 2** | ✅ Implemented | Hardware-accelerated attention (falls back gracefully) |
| **Rotary Position Embeddings (RoPE)** | ✅ Implemented | Relative position encoding with extrapolation |
| **SwiGLU Activation** | ✅ Implemented | State-of-the-art FFN activation (3-matrix gating) |
| **Pre-LayerNorm** | ✅ Implemented | Stable training without extensive warmup |
| **Causal Masking** | ✅ Implemented | Autoregressive left-to-right generation |
| **KV Caching** | ✅ Implemented | Efficient generation with cached key-value pairs |
| **HuggingFace Integration** | ✅ Implemented | Full `PreTrainedModel` / `PretrainedConfig` compatibility |
| **SentencePiece Tokenizer** | ✅ Implemented | Unigram algorithm with special reasoning tokens |
| **Expert Iteration Training** | ✅ Implemented | Self-improving generate → filter → train loop |
| **Scaling Presets** | ✅ Implemented | 138M → 2.7B with drop-in configurations |
| **Training Pipeline** | ✅ Implemented | Mixed precision, gradient accumulation, checkpointing, TensorBoard |
| **Inference Script** | ✅ Implemented | Interactive mode, batch generation, sampling strategies |
| **Validation Scripts** | ✅ Implemented | GQA correctness, loss curve analysis |
| **Data Pipeline** | ✅ Implemented | JSONL, plain text, HuggingFace datasets, mixed weighting |
| **Documentation** | ✅ Implemented | Full guide suite — architecture, training, inference, scaling, contributing |

### Coming Soon

| Component | Status | Priority |
|-----------|--------|----------|
| **Mixture of Experts (MoE)** | Planned | High |
| **Distributed Training (FSDP)** | Planned | High |
| **Evaluation Benchmarks** | Planned | High |
| **AWQ/GPTQ Quantisation** | Planned | Medium |
| **PagedAttention / vLLM** | Planned | Medium |
| **GQA with Multi-head Latent Attention (MLA)** | Researching | Low |

---

## How to Contribute

See the full [CONTRIBUTING.md](docs/CONTRIBUTING.md) guide for details, but here are the high-impact areas:

### 🏗️ Architecture

- New attention variants (sliding window, sparse, MLA)
- Mixture of Experts
- Alternative position encodings (ALiBi, xPos, YaRN)
- Normalisation improvements (RMSNorm, QKNorm)

### 🚀 Performance

- Flash Attention 3 support
- Kernel fusion for SwiGLU
- INT8/FP8 quantisation
- Distributed training (FSDP, DeepSpeed)
- vLLM/PagedAttention integration

### 📊 Evaluation

- MMLU benchmark integration
- GSM8K math reasoning evaluation
- HumanEval code generation
- BigBench reasoning tasks

### 📚 Documentation & Education

- Tutorials ("Train your first model in 1 hour")
- Architecture visualisations
- Jupyter notebooks for interactive exploration
- Video content / animated explainers

---

## Sharing Trained Weights

### Via HuggingFace Hub

The trainer supports automatic upload to HuggingFace Hub:

```yaml
# In base_config.yaml
checkpointing:
  hub_upload_enabled: true
  hub_repo_id: "your-username/reasoning-llm-checkpoints"
```

Or manually:

```bash
huggingface-cli login
python scripts/train.py --config configs/base_config.yaml
```

### Via Direct Download

Checkpoints are saved as standard `model.safetensors` files:

```
checkpoints/checkpoint-25000/
├── model.safetensors
├── config.json
├── optimizer.pt
├── scheduler.pt
└── training_state.pt
```

Share the `checkpoint-25000` directory. Others can load it with:

```python
from src.model import ReasoningLLMForCausalLM
model = ReasoningLLMForCausalLM.from_pretrained("path/to/checkpoint-25000")
```

### Via Community Hub

We encourage sharing:
- Trained weights (via HuggingFace Hub or direct download)
- Training configurations (YAML files)
- Dataset contributions (JSONL files)
- Benchmark results

---

## Community Resources

| Resource | Link |
|----------|------|
| **GitHub Issues** | Report bugs, request features |
| **Pull Requests** | Submit contributions |
| **Discussions** | Ask questions, share results |
| **HuggingFace Hub** | Share trained weights |

---

## Frequently Asked Questions

### Do I need a GPU?

No — the model trains on CPU, but it's very slow for full training. Use the test config (`test_config.yaml`) for CPU smoke testing. For actual training, a GPU with 6GB+ VRAM is recommended.

### Can I use this for commercial purposes?

Yes — the MIT License permits commercial use. You can train, deploy, and sell models built with this architecture.

### How is this different from Llama 3?

This project implements the same architectural decisions (GQA, RoPE, SwiGLU, Pre-LN, Flash Attention 2) but is:
- **Smaller** — designed for 138M–2.7B parameters (vs. Llama 3's 8B+)
- **Trainable from scratch** — no dependency on pre-trained weights
- **Reasoning-focused** — includes expert iteration training, reasoning tokens, and chain-of-thought support
- **Community-driven** — built to be contributed to, not consumed as an API

### Can I load this in HuggingFace transformers?

Yes — `ReasoningLLMConfig` and `ReasoningLLMForCausalLM` extend `PretrainedConfig` and `PreTrainedModel` respectively. You can use:

```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("checkpoints/checkpoint-25000")
```

### How do I train on my own data?

Place your data in `data/train/` as JSONL files. See [DATASET_PIPELINE.md](docs/DATASET_PIPELINE.md) for format details. Then run:

```bash
python scripts/train.py --config configs/base_config.yaml
```

### Do I need to train a tokenizer?

A pre-trained tokenizer is included. For best results, train your own on your domain-specific data:

```bash
python scripts/train_tokenizer.py --data_dir data/raw --vocab_size 16000
```

### Can I contribute if I'm not a machine learning expert?

Yes — documentation, testing, data preparation, and educational content are all valuable contributions. See [CONTRIBUTING.md](docs/CONTRIBUTING.md) for guidance.

---

*The architecture is open. Train on your data. Share your weights. Contribute your improvements.*