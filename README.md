# N-gram Language Model

A from-scratch implementation of statistical N-gram language models (Bigram, Trigram, 5-gram) and a neural network baseline, built on a custom autograd engine (`minigrad`), trained on a dataset of human names.

---

## Project Structure

```
├── model.py          # Statistical N-gram models (Bigram, Trigram, 5-gram)
├── bigram_nn.py      # Neural network bigram model using minigrad
├── names.txt         # Dataset (~32K names)
├── results.txt       # Evaluation results
└── minigrad/
    ├── engine.py     # Scalar autograd engine (Value class)
    ├── nn.py         # Neuron, Layer, MLP
    ├── optimizer_zoo.py  # AdamW optimizer
    ├── functional.py
    └── base.py
```

---

## How It Works

### Statistical N-gram Models (`model.py`)

Each model counts co-occurrences of character sequences and converts them to probabilities using **Laplace (add-1) smoothing** to handle unseen n-grams.

- **Bigram**: predicts next character from 1 previous character → `P(cₙ | cₙ₋₁)`
- **Trigram**: conditions on 2 previous characters → `P(cₙ | cₙ₋₂, cₙ₋₁)`
- **5-gram**: conditions on 4 previous characters → `P(cₙ | cₙ₋₄, cₙ₋₃, cₙ₋₂, cₙ₋₁)`

Words are wrapped with a special `~` token to mark start/end boundaries.

### Neural Network Model (`bigram_nn.py`)

A small MLP trained with a custom autograd engine (`minigrad`) to learn bigram character distributions. Uses:
- ReLU hidden layers + Softmax output
- AdamW optimizer with early stopping
- Cross-entropy loss (negative log-likelihood)

---

## Results

Evaluated on the full dataset (260,179 samples, vocabulary size = 27).

| Model    | Test Perplexity |
|----------|-----------------|
| Bigram   | 2.4544          |
| Trigram  | 2.0012          |
| **5-gram**   | **2.0241**      |

> Lower perplexity = better model. Perplexity measures how "surprised" the model is by the test data.

---

## Why 5-gram is Better than Bigram

The core reason is **longer context**. A bigram only sees the immediately preceding character to predict the next one. A 5-gram sees the last 4 characters, which captures much richer patterns in name structure.

For example, given the prefix `"mari"`, a bigram only knows the last character is `"i"` and must guess the next one from that alone. A 5-gram knows the full sequence `"mari"` and can confidently predict `"a"` to complete `"maria"` — a pattern it has seen many times.

**Why 5-gram slightly underperforms Trigram on this dataset:**

The 5-gram achieves a perplexity of **2.0241** vs the Trigram's **2.0012**. This is a known trade-off:

- Names are short (avg ~6 characters), so 4-character contexts are often at word boundaries where counts are sparse.
- The 5-gram count table has `27⁵ ≈ 14.3 million` entries, most of which are zero. Laplace smoothing partially compensates, but it distributes probability mass too uniformly across unseen 5-grams, slightly hurting performance.
- The Trigram hits the sweet spot: enough context to capture structure, small enough table to have reliable counts.

Despite this, the 5-gram is still significantly better than the Bigram (2.0241 vs 2.4544), confirming that **more context helps**, and the gap between Trigram and 5-gram is small (~0.023), suggesting the model is close to saturation for this character-level task.

---

## Setup

```bash
pip install torch matplotlib
```

Run the statistical models:
```bash
python model.py
```

Run the neural network model:
```bash
python bigram_nn.py
```

---

## Future Work

### Kneser-Ney Smoothing

The current models use **Laplace (add-1) smoothing**, which is a naive approach — it adds 1 to every count regardless of how informative that n-gram is. This over-smooths frequent patterns and under-smooths rare ones.

**Kneser-Ney smoothing** is the gold standard for statistical language models and would directly address this. It works by:

1. **Absolute discounting**: subtracting a fixed discount `d` (typically ~0.75) from all non-zero counts instead of adding 1 to all counts.
2. **Continuation probability**: the lower-order backoff distribution is not the raw unigram frequency, but rather the number of *unique contexts* a character appears in. A character that appears in many different contexts is a better "generic" predictor.

The formula for a trigram under Kneser-Ney is:

```
P_KN(cₙ | cₙ₋₂, cₙ₋₁) = max(C(cₙ₋₂,cₙ₋₁,cₙ) - d, 0) / C(cₙ₋₂,cₙ₋₁)
                         + λ(cₙ₋₂,cₙ₋₁) * P_KN(cₙ | cₙ₋₁)
```

Where `λ` is a normalization factor that ensures probabilities sum to 1.

This would likely push the 5-gram perplexity below the Trigram's 2.0012, since it handles sparse high-order counts far more gracefully than Laplace smoothing.
