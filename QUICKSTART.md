# Quick Start Guide — Deep Reasoning LLM

This repository implements a from-scratch reasoning-focused transformer language model. It is open source so the community can contribute to the architecture and train their own models on their own datasets.

## Philosophy

- **Community-driven architecture** — contribute improvements that benefit everyone
- **Train on your own data** — no reliance on pre-trained weights from closed models
- **Weight portability** — anyone can load and run weights trained by others

## Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended: 16GB+ VRAM for base model)
- 50GB+ free disk space

## Step 1: Setup

```bash
git clone <your-fork>
cd llm_self-attention
make install
```

Or manually:

```bash
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

## Step 2: Generate Sample Data

```bash
make data
```

This creates a small dataset at `data/train/train.jsonl` and `data/eval/eval.jsonl`.

## Step 3: Train the Tokenizer

```bash
make tokenizer
```

Trains a SentencePiece Unigram tokenizer on your dataset (vocab size: 50,000 by default).

## Step 4: Start Training

```bash
make train
```

Uses the configuration in `configs/base_config.yaml` by default.

To train with a specific preset:

```bash
python3 scripts/train.py --preset nano      # 138M parameters (~4 GB VRAM)
python3 scripts/train.py --preset base      # 190M parameters (~6 GB VRAM)
python3 scripts/train.py --preset medium    # 460M parameters (~12 GB VRAM)
python3 scripts/train.py --preset large     # 1.2B parameters (~24 GB VRAM)
python3 scripts/train.py --preset xlarge    # 2.7B parameters (~48 GB VRAM)
```

## Step 5: Run Inference

```bash
make inference
```

Or:

```bash
python3 scripts/inference.py --prompt "Your question here"
```

## Custom Training

Override any config parameter from the command line:

```bash
python3 scripts/train.py \
    --preset base \
    --learning_rate 1e-4 \
    --batch_size 4 \
    --max_steps 50000
```

## Next Steps

- See [SCALING_GUIDE.md](./SCALING_GUIDE.md) for details on each preset
- See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full architecture reference
- See [EXPERT_ITERATION_READY.md](./EXPERT_ITERATION_READY.md) for self-improvement training
- See [GQA_FLASH_ATTENTION_UPGRADE.md](./GQA_FLASH_ATTENTION_UPGRADE.md) for attention mechanism details