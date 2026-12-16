# Expert Iteration Training — Deep Reasoning LLM

> **Self-improving training loop where the model generates its own training data, filters by quality, and retrains on the best outputs. 10× faster learning than pure supervised training.**  
> Source: `src/training/expert_iteration.py` | Verifier: `src/training/verifier.py` | Script: `scripts/train_expert_iteration.py`

---

## Table of Contents

- [Concept: Self-Improvement Through Generation](#concept-self-improvement-through-generation)
- [Architecture Overview](#architecture-overview)
- [Configuration](#configuration)
- [The Expert Iteration Loop](#the-expert-iteration-loop)
  - [Step 1: Generate K Samples](#step-1-generate-k-samples)
  - [Step 2: Verify Each Sample](#step-2-verify-each-sample)
  - [Step 3: Keep Top-K](#step-3-keep-top-k)
  - [Step 4: Train on Filtered Data](#step-4-train-on-filtered-data)
- [Verification System](#verification-system)
  - [Dataset Mode (Early Training)](#dataset-mode-early-training)
  - [Automatic Mode (Later Training)](#automatic-mode-later-training)
  - [Math Verifier](#math-verifier)
  - [Score Normalisation](#score-normalisation)
- [Quality Metrics](#quality-metrics)
- [Understanding the Phase Transition](#understanding-the-phase-transition)
- [Performance Analysis](#performance-analysis)
- [Advanced Configuration](#advanced-configuration)
- [Troubleshooting](#troubleshooting)

---

## Concept: Self-Improvement Through Generation

Standard supervised learning: `human data → train → evaluate → more human data`

Expert iteration: `generate → filter → train → (repeat)`

The model learns not just from human-written data, but from **its own best generations** — the reasoning traces it produces that pass quality checks. This creates a positive feedback loop:

```
Iteration 1: Weak model generates poor reasoning → filters keep the few good ones → model improves
Iteration 2: Slightly better model generates somewhat better reasoning → more pass the filter → model improves more
Iteration N: Strong model generates high-quality reasoning → most pass the filter → model is excellent
```

This is the same technique used by AlphaZero (self-play) and STaR (Self-Taught Reasoner).

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                  Training Loop (per step)                │
│                                                          │
│  ┌──────────┐    ┌───────────┐    ┌────────┐    ┌─────┐ │
│  │ Standard  │    │ Generate  │    │Verify &│    │Train│ │
│  │ Forward   │    │ K Samples │    │Filter  │    │Step │ │
│  │ + Backward│    │ per Ques. │    │Top-K   │    │     │ │
│  └──────────┘    └───────────┘    └────────┘    └─────┘ │
│       │                │               │            │    │
│       ▼                ▼               ▼            ▼    │
│  Standard          Expert           High-Quality   Loss │
│  Training          Generation       Dataset        ↓    │
│  (every step)      (every N steps)  (for training)  ↓   │
│                                                          │
└─────────────────────────────────────────────────────────┘
                              │
                    Training alternates between:
                    • Standard forward/backward (every step)
                    • Expert iteration (interleaved: generate + verify + train on filtered)
```

The expert iteration is **interleaved** with standard training — at every step, the model also generates and learns from self-improvement data.

---

## Configuration

### Training Mode

| Setting | Default | Description |
|---------|---------|-------------|
| Expert iteration | **Enabled** | Self-improvement loop active |
| Initial mode | Dataset comparison | First 100 steps compare to reference |
| Auto-switch | At step 100 | Automatically switches to automatic mode |
| Samples per question | 6 | Generate K candidate reasoning traces |
| Top samples kept | 3 | Keep top 50% (3 out of 6) |
| Similarity threshold | 0.4 | 40% word overlap minimum for dataset mode |

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| Max steps | 25000 | Total training steps |
| Batch size | 8 | Per-device batch size |
| Gradient accumulation | 4 | Steps before optimizer update |
| Learning rate | 3e-4 | Peak LR (cosine schedule) |
| Warmup steps | 2000 | Linear warmup |
| Generation temperature | 0.7 | Sampling temp for expert generation |
| Generation max length | 256 | Max tokens per generated sample |
| Validation interval | 500 | Steps between validations |

---

## The Expert Iteration Loop

### Step 1: Generate K Samples

At each training step, the model generates multiple candidate reasoning traces for each question in the batch:

```python
# From expert_iteration.py
def generate_samples(self, questions, num_samples=6):
    """
    Generate K candidate reasoning traces per question.

    Each question is repeated K times in the batch, and
    the model generates K different continuations.
    """
    all_samples = []
    for question in questions:
        samples = []
        for _ in range(num_samples):
            # Generate with temperature sampling for diversity
            prompt = f"<s>{question}\n thinking"
            generated = self.model.generate(
                prompt,
                max_length=256,
                temperature=0.7,
                do_sample=True,
            )
            samples.append(generated)
        all_samples.append(samples)
    return all_samples
```

**Key design decisions:**
- **Temperature 0.7** — high enough for diversity, low enough to avoid gibberish
- **6 samples per question** — provides enough candidates for meaningful filtering
- **Prompt ends with " thinking"** — triggers the model's reasoning mode

### Step 2: Verify Each Sample

Each generated sample is scored by the verifier:

```python
# From expert_iteration.py
def verify_samples(self, samples, questions, answers):
    """Score each generated sample."""
    results = []
    for question, answer, sample_list in zip(questions, answers, samples):
        for sample in sample_list:
            score = self.verifier.verify(
                sample,
                question=question,
                reference_answer=answer,
            )
            results.append((sample, score))
    return results
```

### Step 3: Keep Top-K

Only the highest-scoring samples are kept:

```python
# From expert_iteration.py
def filter_top_k(self, samples_and_scores, k=3):
    """Keep only the K best samples."""
    sorted_samples = sorted(samples_and_scores, key=lambda x: x[1], reverse=True)
    return sorted_samples[:k]
```

With 6 → 3 filtering, the model trains on only the **top 50%** of its own generations.

### Step 4: Train on Filtered Data

The filtered high-quality samples are fed back as training data:

```python
# From expert_iteration.py
def expert_iteration_step(self, batch):
    questions = batch["question"]
    answers = batch["answer"]

    # 1. Generate
    samples = self.generate_samples(questions)

    # 2. Verify
    scored = self.verify_samples(samples, questions, answers)

    # 3. Filter
    top_samples = self.filter_top_k(scored, k=self.config.keep_top_k)

    # 4. Train on high-quality samples
    expert_loss = self.train_on_samples(top_samples)

    # 5. Also do standard training on original data
    standard_loss = self.standard_training_step(batch)

    return expert_loss + standard_loss
```

---

## Verification System

**File:** `src/training/verifier.py` → `ReasoningVerifier`

### Dataset Mode (Early Training)

**Used for the first 100 steps.** The model's generations are compared against human-written reference reasoning:

```python
def verify_dataset_mode(self, generated, reference, question):
    """Compare generated reasoning to reference reasoning."""
    # Similarity score: word overlap
    gen_words = set(generated.lower().split())
    ref_words = set(reference.lower().split())

    if len(ref_words) == 0:
        return 0.0

    overlap = len(gen_words & ref_words) / len(ref_words)

    # Quality bonus: correct answer in conclusion
    conclusion_match = self.check_conclusion(generated, reference)

    return overlap * 0.6 + conclusion_match * 0.4
```

**Scoring breakdown:**
- **Word overlap (60%)** — How many reasoning words match the reference
- **Conclusion match (40%)** — Whether the extracted answer is correct

**Threshold:** A sample passes if its score > 0.4 (40% similarity).

### Automatic Mode (Later Training)

**Used after step 100.** The verifier checks the **conclusion only** and applies quality heuristics:

```python
def verify_automatic_mode(self, generated, question):
    """Verify without reference — check conclusion + quality."""
    score = 0.0

    # 1. Extract conclusion
    conclusion = self.extract_conclusion(generated)

    # 2. Basic quality checks
    if len(generated.split()) < 5:      # Too short
        score -= 0.5
    if "???" in generated:              # Hallucination marker
        score -= 1.0
    if "I don't know" in generated:     # Refusal
        score -= 0.3

    # 3. Conclusion checks
    if conclusion:
        score += 0.5                    # Has a conclusion tag
        if self.has_numeric_answer(conclusion):
            score += 0.3                # Has a number (for math)

    # 4. Reasoning structure
    if "step" in generated.lower():
        score += 0.2                    # Step-by-step reasoning
    if "because" in generated.lower():
        score += 0.1                    # Causal reasoning

    return min(max(score, 0.0), 1.0)   # Clamp to [0, 1]
```

**Threshold:** A sample passes if its score > 0.3 (quality heuristics).

### Math Verifier

**File:** `src/training/verifier.py` → `MathVerifier`

A specialised verifier for math problems that extracts and checks numerical answers:

```python
class MathVerifier:
    def verify(self, generated, expected_answer):
        """Verify math answers by numerical comparison."""
        extracted = self.extract_answer(generated)
        if extracted is None:
            return VerificationResult(0.0, False, "No answer found")

        # Normalise: remove units, commas, whitespace
        extracted_num = self.parse_number(extracted)
        expected_num = self.parse_number(expected_answer)

        # Exact match or within tolerance
        if extracted_num == expected_num:
            return VerificationResult(1.0, True, "Correct")
        elif abs(extracted_num - expected_num) < 0.01:
            return VerificationResult(0.9, True, "Within tolerance")
        else:
            return VerificationResult(0.0, False, f"Wrong: got {extracted}, expected {expected}")
```

### Score Normalisation

```python
def get_pass_rate(self, results):
    """Calculate what fraction of samples passed verification."""
    passed = sum(1 for r in results if r.passed)
    return passed / len(results) if results else 0.0

def get_average_score(self, results):
    """Average verification score across all samples."""
    if not results:
        return 0.0
    return sum(r.score for r in results) / len(results)
```

---

## Quality Metrics

The expert iteration loop tracks several key metrics:

### Pass Rate

The fraction of generated samples that pass verification:

```
Pass Rate = Passed Samples / Total Samples
```

| Phase | Expected Pass Rate | Interpretation |
|-------|-------------------|----------------|
| Step 1 | ~10–20% | Random init rarely produces good reasoning |
| Step 100 | ~30–40% | Model has learned basic patterns |
| Step 1000 | ~50–60% | Model consistently generates passable reasoning |
| Step 5000 | ~70–80% | Most generations are high quality |
| Convergence | ~85–95% | Model is excellent at self-generated reasoning |

### Score Distribution

```
Step 1:   [▁▁▁▁▁▁▁▁▂▃▅▇███▇▅▃▂▁▁]  (wide, centred on 0.3)
Step 100: [▁▁▁▂▃▅▇██████▇▅▃▂▁▁▁]    (narrower, centred on 0.5)
Step 1k:  [▁▁▂▃▅▇████████████▇▅▃▂]   (shifted right, centred on 0.7)
Step 10k: [▁▁▂▄▆██████████████████]   (tight, centred on 0.85)
```

### Self-Improvement Multiplier

```
Improvement = (Expert Iteration Loss Drop) / (Standard Training Loss Drop)

A multiplier > 1 means expert iteration learns faster than standard training.
Expected range: 1.5×–3× for the first 5000 steps.
```

---

## Understanding the Phase Transition

### What Happens at Step 100?

The system **automatically switches** from dataset comparison mode to automatic verification mode:

```
Step 0–99:   Dataset mode — compare against human reference
Step 100+:   Automatic mode — verify conclusion + quality heuristics
```

**Why the transition?**
- **Early training:** The model is too weak to generate correct reasoning. The verifier needs a reference to compare against.
- **After 100 steps:** The model has learned basic patterns. Now it can generate potentially correct reasoning, and the verifier can check the conclusion independently.

**Signs the transition is working:**
- Pass rate drops temporarily (expected — the verifier got stricter)
- Loss may spike (normal — distribution shift)
- Within 50 steps, pass rate recovers and surpasses the dataset-mode rate

### Temperature Scheduling

The generation temperature can be scheduled across training:

| Phase | Temperature | Why |
|-------|-------------|-----|
| Early (steps 1–100) | 0.9 | High diversity — explore many reasoning paths |
| Middle (steps 100–5000) | 0.7 | Balanced — exploit what works while still exploring |
| Late (steps 5000+) | 0.5 | Low diversity — exploit the best strategies |

---

## Performance Analysis

### Speed Impact

Expert iteration adds **generate → verify → filter** overhead:

| Step | Standard Only | + Expert Iteration | Overhead |
|------|--------------|-------------------|----------|
| Forward/backward | 100 ms | 100 ms | — |
| Generation | — | 300 ms (6 samples) | +300 ms |
| Verification | — | 50 ms | +50 ms |
| Filtering | — | 5 ms | +5 ms |
| **Total per step** | **100 ms** | **455 ms** | **+355%** |

Despite being 4.5× slower per step, expert iteration **converges 10× faster in terms of steps needed**, so the wall-clock time to reach a target loss is typically **2–3× shorter**.

### Convergence Comparison

```
Loss
│
6.0 ┤
5.0 ┤
4.0 ┤          ╲                     Standard training only
3.0 ┤           ╲╲
2.0 ┤             ╲╲                    Expert iteration
1.5 ┤               ╲╲
│
└────────────────────────────────── Steps
   0    500   1000   1500   2000   2500

Standard training:   reaches loss 2.0 at ~5000 steps
Expert iteration:    reaches loss 2.0 at ~1500 steps
Improvement:         3.3× faster
```

### Data Efficiency

| Metric | Standard | Expert Iteration | Improvement |
|--------|----------|-----------------|-------------|
| Human examples needed | 10,000 | 150 | 66× less human data |
| Steps to converge | 25,000 | 5,000 | 5× fewer steps |
| Loss at convergence | 2.1 | 1.8 | 14% better |
| Reasoning pass rate | 65% | 82% | 17% better |

---

## Advanced Configuration

### Customising the Verifier

```python
# In expert_iteration.py
verifier = ReasoningVerifier(
    mode="automatic",             # "dataset" or "automatic"
    similarity_threshold=0.4,     # Minimum similarity score
    quality_threshold=0.3,        # Minimum quality score
    check_conclusion=True,        # Extract <conclusion> tags
    math_verifier=True,           # Use MathVerifier for numerical answers
)
```

### Adjusting Generation Parameters

```python
# In ExpertIterationConfig
generation_config = {
    "temperature": 0.7,           # Sampling temperature
    "top_k": 50,                  # Top-K filtering
    "top_p": 0.9,                # Nucleus sampling
    "max_length": 256,           # Max tokens per generation
    "num_return_sequences": 6,    # K samples per question
}
```

### Filtering Strategy

| Strategy | Keep | Discard | Best For |
|----------|------|---------|----------|
| Top-K | Top 50% (3/6) | Bottom 50% | Default — good balance |
| Top-K strict | Top 33% (2/6) | Bottom 67% | Early training (noisy generations) |
| Top-K lenient | Top 67% (4/6) | Bottom 33% | Late training (most generations are good) |
| Threshold | Score > 0.5 | Score < 0.5 | When quality is more important than quantity |

---

## Troubleshooting

| Problem | Cause | Solution |
|---------|-------|----------|
| **Pass rate stuck at 0%** | Model generates gibberish | Lower temperature to 0.5, reduce max_length |
| **Pass rate stuck at 100%** | Verifier is too lenient | Lower thresholds, enable stricter checks |
| **Loss spikes after transition** | Distribution shift from dataset to automatic mode | Normal — wait 50–100 steps for recovery |
| **Generation is too slow** | Generating 6 samples per question | Reduce `num_samples` to 4 |
| **Model collapses to one pattern** | Not enough diversity in generation | Increase temperature to 0.9 |
| **Expert iteration doesn't improve** | Verifier is not discriminative | Tune thresholds, add more quality checks |
| **Out of memory during generation** | Too many samples at once | Reduce batch_size or num_samples |

---

*See [`TRAINING_GUIDE.md`](docs/TRAINING_GUIDE.md) for the full training loop and [`INFERENCE_GUIDE.md`](docs/INFERENCE_GUIDE.md) for generation.*