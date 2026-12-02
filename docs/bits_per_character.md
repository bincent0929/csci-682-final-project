# Comparing Tokenizers Fairly with Bits Per Character (BPC)

When comparing our morpheme model ([TrainMorph.py](../src/final_project/TrainMorph.py)) against the BPE baseline ([TrainBPE.py](../src/final_project/TrainBPE.py)), we **cannot** compare their raw validation losses directly. **Bits per character (BPC)** puts both models on the same scale.

---

## Why Per-Token Loss Is Unfair

In [Transformer.py](../src/final_project/Transformer.py), the loss is standard cross-entropy averaged over predicted tokens:

```python
loss = F.cross_entropy(logits, targets)
```

This measures the average negative log-likelihood (in **nats**) **per token**. Because the two tokenizers split the exact same text into different numbers of tokens, the per-token average is not comparable:

- **200-merge BPE** (`vocab_size = 321`) produces **short, frequent tokens** (often 1–3 characters). Predicting the next token is easier on average (e.g., predicting `g` after `in` is nearly certain), and the total cost of a word is spread across more steps.
- **Morphizer** (`vocab_size = 13,600`) produces **longer tokens** (whole roots, prefixes, and suffixes). Each step has to choose from a much larger vocabulary and carries more characters of information at once, so per-token loss can look higher even if the model assigns a *higher* probability to the full sentence.

### Concrete Example

Suppose both models read the exact same 10-character word and assign it the **exact same total probability** $P(\text{word}) = e^{-4}$ (a total negative log-likelihood of 4 nats):

| Tokenizer | Splits | Tokens ($N$) | Total NLL (nats) | Per-token loss ($\text{NLL}/N$) | BPC ($\text{NLL} / (10 \ln 2)$) |
|---|---|---:|---:|---:|---:|
| Tokenizer A (morpheme-like) | 2 pieces | 2 | 4.0 | **2.00** | **0.577** |
| Tokenizer B (BPE-like) | 4 pieces | 4 | 4.0 | **1.00** | **0.577** |

Even though both models performed identically on the word, per-token loss makes Tokenizer B look twice as good. **BPC correctly shows they are tied.**

---

## What Bits Per Character (BPC) Is — and Why It's Fair

By the chain rule of probability, summing the token-level negative log-likelihoods across a text gives the negative log-probability the model assigns to the entire text:

$$\text{Total NLL (nats)} = -\sum_{t=1}^{N} \log P(x_t \mid x_{<t}) = N \cdot \bar{\mathcal{L}}_{\text{token}}$$

Dividing by $\ln 2$ converts nats to **bits** (base-2 log), and dividing by the **number of raw characters** $C$ in the evaluation text gives **bits per character**:

$$\text{BPC} = \frac{\text{Total NLL (nats)}}{C \cdot \ln 2} = \frac{N}{C} \cdot \frac{\bar{\mathcal{L}}_{\text{token}}}{\ln 2}$$

Why this is fair:

1. **Shared denominator.** $C$ is the character count of the raw evaluation text before tokenization, so it is identical for both models regardless of vocabulary size or token length.
2. **Accounts for token-to-character ratio.** The factor $N / C$ (tokens per character) automatically adjusts for one tokenizer using more or fewer tokens to cover the same text.
3. **Clear interpretation.** BPC is the average number of bits needed to encode one character of the text using the model (lower is better; an ideal compression rate).

---

## How to Compute BPC in This Project

To get a valid comparison between `morph_model.pt` and `bpe_model.pt`:

1. **Use the exact same held-out stories.**
   Currently `splitStories(stories)` in both `TrainMorph.py` and `TrainBPE.py` uses `seed=None`, so each script shuffles differently. Pass a fixed seed (e.g. `splitStories(stories, seed=123)`) during training and evaluation so both models are evaluated on the exact same validation/test stories.

2. **Sum NLL over full stories, not random `genBatch` windows.**
   `estimateLoss` samples random 128-token windows via `genBatch`. Because 128 BPE tokens span fewer characters than 128 morpheme tokens, random token windows don't cover the same text. Instead, run deterministically over every story in the evaluation set (splitting long stories into contiguous chunks of `context_size`) and sum `F.cross_entropy(..., reduction="sum")` across all predicted tokens.

3. **Count $C$ on the raw story strings.**
   Use `sum(len(story) for story in eval_stories)` — the same raw strings passed to both tokenizers.

### Reference Evaluation Sketch

```python
import math
import torch
import torch.nn.functional as F

@torch.no_grad()
def compute_bpc(model, raw_stories, encoded_stories, context_size, device):
    model.eval()
    total_nll_nats = 0.0
    total_tokens = 0
    total_chars = sum(len(s) for s in raw_stories)

    for ids in encoded_stories:
        if len(ids) < 2:
            continue
        # Step through the story in non-overlapping chunks of length context_size
        for start in range(0, len(ids) - 1, context_size):
            x = torch.tensor([ids[start : start + context_size]], dtype=torch.long, device=device)
            y = torch.tensor([ids[start + 1 : start + 1 + context_size]], dtype=torch.long, device=device)
            # Trim x if at the end of the story so x and y have the same length
            x = x[:, : y.shape[1]]
            logits, _ = model(x)
            total_nll_nats += F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
                reduction="sum",
            ).item()
            total_tokens += y.numel()

    bpc = total_nll_nats / (total_chars * math.log(2))
    return bpc, total_nll_nats / total_tokens
```

---

## Important Caveats for Our Setup

Even with BPC, three details in our pipeline can skew the comparison if left unchecked:

1. **`<unk>` tokens make BPC look artificially better.**
   In `TinyStoriesPipeline.encode`, any token not seen in training is replaced with `<unk>`. Predicting `<unk>` is much easier than predicting the exact letters of a rare word, so a model with more `<unk>` tokens gets a "discount" on its NLL.
   - **Always report the `<unk>` rate** (percentage of evaluation tokens that are `<unk>`) alongside BPC.
   - **Control for unknown words:** evaluate on a filtered test set where every word is already known (e.g. in the static morpheme dictionary and training vocabulary) so both models have ~0% `<unk>`.

2. **Sentence-boundary tokens (`<s>`, `</s>`).**
   Both `Morphizer.tokenize` and `TinyStoriesPipeline.tokenizeStories` wrap each NLTK sentence in `<s>` … `</s>`, so both models pay for the same boundary tokens. Keep the same sentence splitter and boundary handling for both.

3. **Canonical morpheme spelling (`tried` → `try` + `ed`, `running` → `run` + `ing`).**
   Strictly speaking, BPC assumes tokenization is lossless (invertible back to the exact original characters). Because `morphemepiece.tsv` maps some inflected words to canonical morphemes whose concatenation differs slightly from the surface spelling, `Morphizer` does not pay bits to distinguish `"tried"` from `"tryed"`. This effect is small, and should be noted when reporting BPC — or eliminated if we add surface-spelling reconstruction or restrict to exact-surface splits.
