# CSCI 682 Final Project: Morpheme-Based Tokenization

Train a small Transformer language model on **morphemes** instead of BPE tokens and compare the two on TinyStories.

## Motivation

- **BPE ignores meaning.** BPE splits words by frequency, so its pieces often cut across real morphemes (`un-happi-ness` vs. whatever the statistics produce). Whether linguistically informed splits help is an open research question ([arXiv:2410.12656](https://arxiv.org/html/2410.12656v4)).
- **People read from partial words.** Readers recognize a word from only some of its letters (typoglycemia; e.g. with vowels removed, "ths sntnc s stll rdbl" is still readable). A model trained on meaningful subword pieces may generalize better across related words.

## Project Layout

- [src/final_project/Morphizer.py](src/final_project/Morphizer.py) — morpheme encoder/decoder backed by MorphemePiece and local Ollama fallback, with reverse-dictionary word recombination.
- [src/final_project/MorphizerTest.py](src/final_project/MorphizerTest.py) — round-trip test script verifying `splitWord` → `recombineWord` encoding and decoding.
- [src/final_project/Transformer.py](src/final_project/Transformer.py) — decoder-only `TransformerLM` with temperature-scaled sampling.
- [src/final_project/TinyStoriesPipeline.py](src/final_project/TinyStoriesPipeline.py) — TinyStories download/loading, train/val/test splitting, BPE, token encoding/decoding, and batching.
- [src/final_project/TrainMorph.py](src/final_project/TrainMorph.py) — trains, saves/loads, and samples from the morpheme model (`src/plots/morph_loss.png`, `src/models/morph_model.pt`), recombining generated morphemes into surface words.
- [src/final_project/TrainBPE.py](src/final_project/TrainBPE.py) — trains and evaluates the BPE baseline (`src/plots/bpe_loss.png`, `src/models/bpe_model.pt`).
- [src/data/datasets.tar.gz](src/data/datasets.tar.gz) — compressed archive containing `morphemepiece.tsv` (MorphemePiece table, 374,182 words) and `dictionary.json` (cached lookup dictionary, 378,319 entries, including words resolved via Ollama). Automatically extracted into `src/data/` on first run of `Morphizer`.
- [src/final_project/CompressDatasets.py](src/final_project/CompressDatasets.py) — re-compresses `src/data/dictionary.json` and `src/data/morphemepiece.tsv` into `src/data/datasets.tar.gz` whenever the local dataset files change.
- [results/runs.md](results/runs.md) — full training logs and generated samples for both models.
- [src/plots/morph_loss.png](src/plots/morph_loss.png) & [src/plots/bpe_loss.png](src/plots/bpe_loss.png) — training/validation loss curves.

## Approach

### `Morphizer` ([src/final_project/Morphizer.py](src/final_project/Morphizer.py))

The tokenizer was moved from the `morphemes` (MorphoLex) library to the **MorphemePiece** dictionary (`src/data/morphemepiece.tsv`) with a local LLM fallback for unknown words:

1. **Load or build the encoder & decoder.** On startup, if neither `src/data/dictionary.json` nor `src/data/morphemepiece.tsv` exists locally, `Morphizer` automatically extracts them from `src/data/datasets.tar.gz`. It then loads `src/data/dictionary.json` into `self.encoder` (word → morphemes) if present; otherwise `buildEncoder()` parses `src/data/morphemepiece.tsv` (374,182 word → morpheme entries) and saves it to `dictionary.json`. Next, `buildDecoder()` builds the reverse `self.decoder` map (`tuple(morphemes)` → word), keeping the first word seen for any duplicate morpheme sequence.
2. **Resolve unknown words with a local LLM (`handleUndefined`).** If a word is missing from the dictionary, `Morphizer` queries a local Ollama model (default `qwen2.5:3b`, `temperature=0`) using a few-shot prompt to split the word into `+`-separated morphemes. The split is validated to make sure:
   - `"".join(pieces) == word`, and
   - no piece shorter than 3 characters is absent from the known morpheme set.
   If validation fails, the word is kept whole. Resolved entries are cached back to `src/data/dictionary.json` at the end of `tokenize()`.
3. **Tokenize text.** Stories are split into sentences with NLTK `sent_tokenize` and wrapped in `<s>` … `</s>`. Words matching `[A-Za-z]+(?:'[A-Za-z]+)?` are split into morphemes; spaces and punctuation stay as their own tokens.
   - When the morphemes join back to the exact lowercase word, original casing is preserved slice-by-slice.
   - When MorphemePiece stores canonical/underlying morphemes that differ from the surface spelling (e.g. `tried` → `["try", "ed"]`, `running` → `["run", "ing"]`, `scared` → `["scare", "ed"]`), those canonical pieces are emitted directly (preserving initial capitalization).
4. **Recombine morphemes (`recombineWord`).** Given a sequence of morphemes, `recombineWord()` looks up `tuple(morphs)` in `self.decoder` to recover the surface word (e.g. `["curve", "ed"]` → `"curved"`), falling back to `"".join(morphs)` if the sequence isn't in the decoder. `TrainMorph.py` uses this in `formatSample()` by buffering consecutive morpheme tokens (tokens in `morphizer.morphs`) and recombining them whenever a non-morpheme token or `</s>` is reached.

### Model & Training ([TrainMorph.py](src/final_project/TrainMorph.py), [TrainBPE.py](src/final_project/TrainBPE.py))

Both scripts share the same `TransformerLM` architecture and training hyperparameters (scaled up from the initial 1,000-story / 2-layer prototype):

| Setting | Value |
|---|---|
| Stories (`maxStories`) | 200,000 (160,000 train / 20,000 val / 20,000 test) |
| Model (`nLayer` / `nHead` / `nEmbed`) | 4 layers / 4 heads / 256 embedding dim |
| Context size | 128 tokens |
| Training steps / batch size | 20,000 steps / batch size 32 |
| Optimizer / learning rate | AdamW, `1e-3` |
| Evaluation | every 1,000 steps, averaged over 5 batches |
| Sampling | 5 samples, 50 new tokens, `temperature = 0.8` |
| BPE-only (`TrainBPE.py`) | `numMerges = 200`, learned on first 2,000 training stories |

Both scripts automatically use `cuda` if available, then `mps`, then `cpu`, and save their loss curves to `src/plots/` and checkpoints (`model`, `tokenToID`, `idToToken`, `settings`) to `src/models/`. `TrainMorph.py` also supports loading a saved `src/models/morph_model.pt` checkpoint (by changing `if True:` to `if False:` in `main()`) to generate samples without retraining, and formats generated tokens through `Morphizer.recombineWord()`.

## Run Results

Full logs and generated samples are in [results/runs.md](results/runs.md), with loss curves in [src/plots/morph_loss.png](src/plots/morph_loss.png) and [src/plots/bpe_loss.png](src/plots/bpe_loss.png). Both runs trained on CUDA for 20,000 steps on 200,000 TinyStories:

| Metric | Morphizer (`TrainMorph.py`) | BPE (`TrainBPE.py`, 200 merges) |
|---|---|---|
| Vocabulary size | 13,600 | 321 |
| Step 1 train / val loss | 9.7067 / 7.5475 | 5.8720 / 5.3549 |
| Step 20,000 train / val loss | 1.1615 / 1.1749 | 1.2600 / 1.2563 |

What the runs showed:

- **No overfitting.** Both models track closely between training and validation loss across all 20,000 steps.
- **Step 1 training loss matches uniform guessing.** Both start near $\ln(V)$ ($\ln(13600) \approx 9.52$ for Morphizer, $\ln(321) \approx 5.77$ for BPE), as expected for an untrained model.
- **Canonical morphemes showed up in the logged samples.** Because `morphemepiece.tsv` maps inflected words to canonical roots and suffixes (`tried` → `try` + `ed`, `running` → `run` + `ing`) and `formatSample` originally joined tokens directly, the samples logged in [results/runs.md](results/runs.md) include forms like `"tryed"` and `"runing"`. `TrainMorph.py` now recombines consecutive morpheme tokens via `Morphizer.recombineWord()` during sample formatting.

> [!IMPORTANT] 
>**Per-token loss isn't directly comparable across tokenizers.** Because Morphizer has a much larger vocabulary (13,600 vs. 321) and longer tokens than 200-merge BPE, a fair quantitative comparison needs a tokenizer-independent metric such as [bits per character (BPC)](docs/bits_per_character.md) on the same split, along with `<unk>` rate tracking.

## Running the Program

The project uses **[uv](https://docs.astral.sh/uv/)** with Python 3.14 (`.python-version`). On Linux and Windows, `pyproject.toml` installs PyTorch from the `pytorch-cu130` index.

1. [Install uv](https://docs.astral.sh/uv/getting-started/installation/), e.g. `curl -LsSf https://astral.sh/uv/install.sh | sh`.
2. From the repo root, install dependencies:
   ```sh
   uv sync
   source .venv/bin/activate   # optional; otherwise prefix commands with `uv run`
   ```
3. One-time NLTK data download (used by `sent_tokenize`):
   ```sh
   uv run python -c "import nltk; nltk.download('punkt_tab')"
   ```
4. *(Only needed if encountering words not already cached in `src/data/dictionary.json`)* Install [Ollama](https://ollama.com/) and pull the default model used by `Morphizer`:
   ```sh
   ollama pull qwen2.5:3b
   ```
5. Download TinyStories into `src/data/tinyStories.jsonl` (200,000 stories to match the default `maxStories` setting):
   ```sh
   uv run python -c "from final_project.TinyStoriesPipeline import downloadTinyStoriesPrefix; print(downloadTinyStoriesPrefix('src/data/tinyStories.jsonl', size=200000))"
   ```
6. Train either model:
   ```sh
   uv run python src/final_project/TrainMorph.py
   uv run python src/final_project/TrainBPE.py
   ```
   - Loss plots are saved to `src/plots/morph_loss.png` and `src/plots/bpe_loss.png`.
   - Model checkpoints are saved to `src/models/morph_model.pt` and `src/models/bpe_model.pt`.
   - To sample from an existing `src/models/morph_model.pt` without retraining, flip `if True:` to `if False:` in `TrainMorph.py`'s `main()` before running it.
   - To run the morpheme encode/decode round-trip test: `uv run python src/final_project/MorphizerTest.py`
   - To update `src/data/datasets.tar.gz` after changes to `dictionary.json` or `morphemepiece.tsv`: `uv run python src/final_project/CompressDatasets.py`
   - To add a dependency: `uv add <package>` (commit both `pyproject.toml` and `uv.lock`).

## Plan

**Done:**
- Replaced the MorphoLex tokenizer with `Morphizer` backed by `morphemepiece.tsv` and local Ollama (`qwen2.5:3b`) fallback for unknown words.
- Scaled both `TrainMorph.py` and `TrainBPE.py` to 200,000 TinyStories, a 4-layer / 256-dim / 128-context Transformer, 20,000 training steps, checkpoint saving, and temperature sampling.
- Recorded full 20,000-step training runs and loss plots for both models ([results/runs.md](results/runs.md)).
- Added reverse-dictionary morpheme decoding (`Morphizer.recombineWord`, `MorphizerTest.py`), integrated morpheme recombination into `TrainMorph.py`'s `formatSample()`, and added saved-checkpoint loading to `TrainMorph.py`.

**Next:**
- Evaluate both saved models on the same seeded split using **bits per character (BPC)** so the tokenizers can be compared fairly, and measure the `<unk>` rate on validation/test data.
- Possibly control for new-word morphemization by restricting to known morphemized words in a static dictionary, isolating the effect of morpheme tokenization versus standard tokenization on word output performance.
- Compare against a BPE baseline with a closer vocabulary size (currently 200 merges / 321 tokens vs. 13,600 morphemes).
- Refine morpheme recombination edge cases (e.g. deduplicating conflicting morpheme-to-word mappings in `decoder` such as `"happiness"` in `MorphizerTest.py`) and apostrophe/possessive handling in unknown-word splitting.
- Test evaluation on morpheme-rich or unseen-composition words (where roots and affixes were seen separately during training).

## License

The code, trained models, and results are licensed under the [Apache License 2.0](LICENSE).

The bundled data keeps its original licensing: the MorphemePiece table is Apache-2.0, and the TinyStories subset is [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). See [NOTICE](NOTICE) for sources and attribution.
