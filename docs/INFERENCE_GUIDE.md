# Inference Guide — Deep Reasoning LLM

> **Complete reference for text generation, sampling strategies, interactive mode, and performance.**  
> Script: `scripts/inference.py`

---

## Table of Contents

- [Quick Start](#quick-start)
- [Interactive Mode](#interactive-mode)
- [Batch Generation](#batch-generation)
- [Sampling Strategies](#sampling-strategies)
  - [Temperature](#temperature)
  - [Top-K Sampling](#top-k-sampling)
  - [Top-P (Nucleus) Sampling](#top-p-nucleus-sampling)
  - [Combined Strategy](#combined-strategy)
  - [Greedy vs. Sampling](#greedy-vs-sampling)
- [Generation Parameters Reference](#generation-parameters-reference)
- [Reasoning-Specific Generation](#reasoning-specific-generation)
  - [Chain-of-Thought Prompting](#chain-of-thought-prompting)
  - [Controlling Reasoning Depth](#controlling-reasoning-depth)
  - [Extracting Structured Answers](#extracting-structured-answers)
- [Performance Optimization](#performance-optimization)
  - [KV Caching](#kv-caching)
  - [Batch Inference](#batch-inference)
  - [Precision](#precision)
- [Programmatic Usage](#programmatic-usage)
- [Serving as an API](#serving-as-an-api)
- [Troubleshooting](#troubleshooting)

---

## Quick Start

```bash
# Single generation
python scripts/inference.py \
    --checkpoint checkpoints/checkpoint-25000 \
    --prompt "What is 2+2?" \
    --max_length 100

# Interactive mode
python scripts/inference.py \
    --checkpoint checkpoints/checkpoint-25000 \
    --interactive
```

---

## Interactive Mode

Start an interactive REPL where you type prompts and the model responds:

```bash
python scripts/inference.py \
    --checkpoint checkpoints/checkpoint-25000 \
    --interactive \
    --temperature 0.7 \
    --top_p 0.9
```

**Example session:**

```
Loading tokenizer...
✓ Tokenizer loaded
Loading model from checkpoints/checkpoint-25000...
✓ Model loaded on cpu
✓ Model parameters: 137.52M

═══════════════════════════════════════════════════════════════
Interactive Generation Mode
Type 'quit' or 'exit' to stop
═══════════════════════════════════════════════════════════════

Prompt: What is the capital of France?

Generating...

------------------------------------------------------------
Generation 1:
The capital of France is Paris.
------------------------------------------------------------

Prompt: If a train travels at 60 mph for 2.5 hours, how far does it go?

Generating...

------------------------------------------------------------
Generation 1:
The distance is 60 × 2.5 = 150 miles.
------------------------------------------------------------

Prompt: quit
```

**Interactive mode features:**
- Multi-line prompts: keep typing, press Enter twice to submit
- History: use ↑/↓ to cycle through previous prompts
- Ctrl+C / Ctrl+D to exit
- Configurable generation parameters via command line

---

## Batch Generation

Generate multiple responses to one or more prompts:

```bash
# Multiple sequences for the same prompt
python scripts/inference.py \
    --checkpoint checkpoints/checkpoint-25000 \
    --prompt "Solve for x: 2x + 5 = 13" \
    --num_sequences 3 \
    --temperature 0.9

# Output:
# Generation 1: 2x + 5 = 13, subtract 5: 2x = 8, divide by 2: x = 4
# Generation 2: Let me solve: 2x = 13 - 5 = 8, so x = 4
# Generation 3: First, 2x = 13 - 5 = 8. Then x = 8/2 = 4. The answer is x = 4.
```

**Note:** The model generates `num_sequences` independent continuations from the same prompt. Each uses a different random seed, so outputs are diverse (especially at higher temperatures).

---

## Sampling Strategies

### Temperature

Controls the **randomness** of token selection:

```
p(token) = exp(logit / T) / Σ exp(logit / T)
```

| Temperature | Behaviour | Use Case |
|-------------|-----------|----------|
| **0.0** (greedy) | Always pick the most likely token | Deterministic, factual answers |
| **0.3–0.5** | Focused, low randomness | Code generation, math |
| **0.7–0.9** | Balanced creativity | General chat, reasoning (default) |
| **1.0–1.2** | High randomness | Brainstorming, creative writing |
| **>1.5** | Near-random token selection | Unlikely to produce coherent text |

**Visualization:**

```
T=0.3:    ████████████░░░░░░░░░░  (narrow, peaked distribution)
T=0.7:    ██████░░░░░░░░░░░░░░░░  (moderate spread)
T=1.0:    ████░░░░░░░░░░░░░░░░░░  (natural distribution)
T=1.5:    ██░░░░░░░░░░░░░░░░░░░░  (near-uniform)
```

### Top-K Sampling

Keep only the **K most probable tokens** and redistribute probability among them:

```python
# K=50: Only the 50 most likely tokens can be selected
probs = torch.topk(logits, k=50)
```

| K | Behaviour |
|---|-----------|
| **1** | Equivalent to greedy decoding |
| **10** | Very conservative, high-quality |
| **50** | Good balance (default) |
| **100** | More diverse, some risk |
| **Disabled (0)** | All tokens considered |

**When to use top-K:**
- Prevents extremely unlikely tokens from being selected
- Useful at high temperatures to avoid gibberish
- Standard for most generation tasks

### Top-P (Nucleus) Sampling

Keep the **smallest set of tokens whose cumulative probability exceeds P**:

```python
# P=0.9: Keep tokens until cumulative prob reaches 0.9
sorted_probs = sort(probs, descending=True)
cumsum = cumsum(sorted_probs)
keep = cumsum <= 0.9
```

| P | Behaviour |
|---|-----------|
| **0.5** | Very conservative, only the most likely tokens |
| **0.9** | Dynamic — includes more tokens when distribution is flat, fewer when peaked (default) |
| **0.95** | Includes most reasonable tokens |
| **1.0** | All tokens considered (equivalent to no top-P) |

**Why top-P is better than top-K:** Top-P adapts to the shape of the probability distribution. When one token dominates (e.g., "the" in most contexts), top-P selects only that token. When many tokens are plausible, it includes more options.

### Combined Strategy

The best results come from combining all three:

```bash
# Balanced: creative but coherent
--temperature 0.7 --top_k 50 --top_p 0.9

# Focused: precise reasoning
--temperature 0.3 --top_k 10 --top_p 0.5

# Exploratory: diverse reasoning paths
--temperature 1.0 --top_k 100 --top_p 0.95
```

**Recommended settings by task:**

| Task | Temperature | Top-K | Top-P |
|------|-------------|-------|-------|
| Math reasoning | 0.3 | 10 | 0.5 |
| Code generation | 0.3 | 20 | 0.7 |
| General QA | 0.5 | 40 | 0.8 |
| Creative reasoning | 0.7 | 50 | 0.9 |
| Brainstorming | 1.0 | 100 | 0.95 |

### Greedy vs. Sampling

```bash
# Greedy (deterministic)
python scripts/inference.py \
    --checkpoint checkpoints/checkpoint-25000 \
    --prompt "The capital of France is" \
    --temperature 0.0

# Sampling (non-deterministic)
python scripts/inference.py \
    --checkpoint checkpoints/checkpoint-25000 \
    --prompt "The capital of France is" \
    --temperature 0.7 --do_sample True
```

**Greedy** always produces the same output for the same input. **Sampling** produces different outputs each time (unless you set `torch.manual_seed()`).

---

## Generation Parameters Reference

| Parameter | Flag | Default | Description |
|-----------|------|---------|-------------|
| **Max length** | `--max_length` | 200 | Max tokens to generate (excluding prompt) |
| **Temperature** | `--temperature` | 0.7 | Sampling temperature (0 = greedy) |
| **Top-K** | `--top_k` | 50 | Keep only top K tokens |
| **Top-P** | `--top_p` | 0.9 | Nucleus sampling threshold |
| **Num sequences** | `--num_sequences` | 1 | Number of generations per prompt |
| **Repetition penalty** | (in code) | 1.0 | Penalise repeated tokens (>1 reduces repetition) |
| **Do sample** | (in code) | True | If False, always greedy decode |
| **Pad token ID** | (auto) | tokenizer.pad_token_id | Token for padding |
| **EOS token ID** | (auto) | tokenizer.eos_token_id | Token that stops generation |

### Repetition Penalty

```python
# From model.py — can be added to inference
repetition_penalty = 1.1  # Penalise tokens that already appeared
# Score = logit / penalty if token was seen, logit otherwise
```

| Penalty | Effect |
|---------|--------|
| 1.0 | No penalty (default) |
| 1.05–1.1 | Mild reduction in repetition |
| 1.2 | Strong anti-repetition |
| >1.5 | May cause unnatural text |

---

## Reasoning-Specific Generation

### Chain-of-Thought Prompting

The model was trained with reasoning tokens. For best results, structure your prompts to elicit reasoning:

```bash
# Direct question (model may or may not reason)
python scripts/inference.py --prompt "What is 15 × 7?"

# With reasoning trigger (encourages step-by-step)
python scripts/inference.py --prompt "Let's think step by step: What is 15 × 7?"

# With explicit reasoning format
python scripts/inference.py --prompt "Question: What is 15 × 7?\n Reasoning:"
```

The model was trained on the format:
```
<s>Question
 thinkingReasoning steps here
 response
<conclusion>Answer here</conclusion></s>
```

So prompting with " thinking" after a question can trigger this structured reasoning.

### Controlling Reasoning Depth

The `reasoning_depth` config parameter (default: 3) controls the maximum number of reasoning steps the model can generate. You can influence this through prompting:

```bash
# Shallow reasoning (quick answer)
python scripts/inference.py --prompt "Answer briefly: What is 15 × 7?"

# Deep reasoning (step by step)
python scripts/inference.py --prompt "Solve step by step with detailed explanation: What is 15 × 7?"
```

### Extracting Structured Answers

When the model outputs `<conclusion>...</conclusion>` tags, you can extract the answer programmatically:

```python
import re

def extract_answer(text):
    match = re.search(r'<conclusion>(.*?)</conclusion>', text, re.DOTALL)
    return match.group(1).strip() if match else text

# Example
output = "Let's multiply 15 by 7. 15 × 7 = (10 × 7) + (5 × 7) = 70 + 35 = 105.\n<conclusion>105</conclusion>"
answer = extract_answer(output)  # "105"
```

---

## Performance Optimization

### KV Caching

The model uses **key-value caching** (`use_cache=True` in config) to avoid recomputing attention keys and values for previously generated tokens. This makes generation **O(n²) → O(n)** in practice:

```
Without KV cache (per token): Q × K^T over all previous tokens = O(n²)
With KV cache (per token):     Q × K_cache^T (K_cache already computed) = O(n)
```

KV caching is **enabled by default** in the config (`model.use_cache: true`).

**Memory impact:** Each cached token stores `2 × num_layers × num_kv_heads × d_head` values. For the small model:

```
KV cache per token: 2 × 12 × 4 × 64 = 6,144 values ≈ 24 KB (FP32)
KV cache at 512 tokens: 512 × 24 KB ≈ 12 MB
```

### Batch Inference

For processing multiple prompts efficiently, use the model's batch generation:

```python
# The model can generate for multiple prompts in one call
prompts = ["What is 2+2?", "What is 3+3?", "What is 4+4?"]
inputs = tokenizer(prompts, return_tensors="pt", padding=True)
outputs = model.generate(**inputs, max_length=50)
```

**Note:** The current `scripts/inference.py` generates one prompt at a time. For batch inference, use the programmatic API (see below).

### Precision

For inference, you can use lower precision for 2× memory reduction and faster generation:

```python
# Half-precision inference (requires compatible GPU)
model = model.half()  # FP16
model = model.to(torch.bfloat16)  # BF16 (Ampere+ GPUs)

# CPU inference (no precision change needed)
model = model.to("cpu")
```

**Performance comparison (small model):**

| Device | Precision | Speed (tokens/sec) |
|--------|-----------|-------------------|
| RTX 4090 | FP16 | ~200 tok/s |
| RTX 4090 | FP32 | ~120 tok/s |
| M2 Ultra | FP32 | ~40 tok/s |
| M1 Pro | FP32 | ~20 tok/s |
| CPU (modern) | FP32 | ~5 tok/s |

---

## Programmatic Usage

For integrating the model into your own Python scripts:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.model import ReasoningLLMForCausalLM
from src.tokenizer import load_tokenizer
import torch

# 1. Load model and tokenizer
checkpoint_path = "checkpoints/checkpoint-25000"
tokenizer = load_tokenizer("tokenizer/tokenizer.model")
model = ReasoningLLMForCausalLM.from_pretrained(checkpoint_path)

# 2. Move to device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# 3. Prepare input
prompt = "Let's think step by step: If a rectangle has length 10 and width 5, what is its area?"
inputs = tokenizer(prompt, return_tensors="pt").to(device)

# 4. Generate
with torch.no_grad():
    outputs = model.generate(
        inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=200,
        temperature=0.7,
        top_k=50,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        num_return_sequences=1,
    )

# 5. Decode
generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(generated)
```

---

## Serving as an API

For production use, you can wrap the model in a simple API server:

```python
# inference_server.py
from flask import Flask, request, jsonify
app = Flask(__name__)

# Load model once at startup
model, tokenizer = load_model_and_tokenizer(checkpoint_path)

@app.route("/generate", methods=["POST"])
def generate():
    data = request.json
    prompt = data.get("prompt", "")
    max_length = data.get("max_length", 200)
    temperature = data.get("temperature", 0.7)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=max_length, temperature=temperature)

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return jsonify({"generated": text})

if __name__ == "__main__":
    app.run(port=5000)
```

```bash
# Start server
python inference_server.py

# Query
curl -X POST http://localhost:5000/generate \
    -H "Content-Type: application/json" \
    -d '{"prompt": "What is 2+2?", "max_length": 50}'
```

---

## Troubleshooting

| Problem | Cause | Solution |
|---------|-------|----------|
| **Model generates gibberish** | Temperature too high | Lower to 0.3–0.7 |
| **Model repeats same phrase** | Repetition penalty needed | Add `repetition_penalty=1.1` |
| **Very slow generation** | CPU inference or no KV cache | Use GPU or check `use_cache: true` |
| **Out of memory** | Too many tokens at once | Reduce `max_length`, use batch_size=1 |
| **Always same output** | Temperature = 0.0 (greedy) | Set `temperature > 0` and `do_sample=True` |
| **Stops too early** | EOS token generated early | Check for `</s>` in training data |
| **Model ignores prompt** | Prompt format mismatch | Try "Question: ...\n Reasoning:" format |
| **Output has no reasoning** | Prompt didn't trigger reasoning | Add "Let's think step by step:" prefix |

---

## See Also
- [Training Guide](TRAINING_GUIDE.md) — training the model before inference
- [Tokenization](TOKENIZATION.md) — tokenizer encoding/decoding details
- [Expert Iteration](../EXPERT_ITERATION_READY.md) — improving model quality through self-play
- [GQA Flash Attention Upgrade](../GQA_FLASH_ATTENTION_UPGRADE.md) — inference speed benchmarks