# Morpheme Tokenization for LLMs
# Compare the morpheme and BPE models using bits per character (BPC)

import math
from pathlib import Path
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer
from final_project.Transformer import TransformerLM
from final_project.TinyStoriesPipeline import cleanText, encode, loadStoriesFromJsonl, splitStories, tokenizeStories
from final_project.Morphizer import Morphizer

def loadModel(path: str, device: torch.device) -> tuple[TransformerLM, dict[str, int]]:
  saved = torch.load(path)

  tokenToID = saved["tokenToID"]

  contextSize = saved["settings"]["context_size"]
  nEmbed = saved["settings"]["n_embed"]
  nHead = saved["settings"]["n_head"]
  nLayer = saved["settings"]["n_layer"]

  model = TransformerLM(vocab_size=len(tokenToID),
                        context_size=contextSize,
                        n_embed=nEmbed,
                        n_head=nHead,
                        n_layer=nLayer).to(device)

  model.load_state_dict(saved["model"])
  model.eval()
  return model, tokenToID

@torch.no_grad()
def totalLoss(model: TransformerLM, data: list[list[int]], contextSize: int, device: torch.device) -> float:
  total = 0.0
  for ids in data:
    for start in range(0, len(ids) - 1, contextSize):
      y = ids[start + 1:start + contextSize + 1]
      x = ids[start:start + len(y)]
      X = torch.tensor([x], dtype=torch.long, device=device)
      Y = torch.tensor(y, dtype=torch.long, device=device)
      logits, _ = model(X)
      total += F.cross_entropy(logits[0], Y, reduction="sum").item()
  return total

def main() -> None:
  device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

  dataPath = str(Path(__file__).resolve().parents[1] / "data" / "tinyStories.jsonl")
  morphPath = str(Path(__file__).resolve().parents[1] / "models" / "morph_model.pt")
  bpePath = str(Path(__file__).resolve().parents[1] / "models" / "bpe_model.pt")
  tokenizerPath = str(Path(__file__).resolve().parents[1] / "models" / "bpe_tokenizer.json")
  maxStories: int = 200000
  numPassages = 2000
  contextSize = 128

  morphModel, morphToID = loadModel(morphPath, device)
  bpeModel, bpeToID = loadModel(bpePath, device)
  morphizer = Morphizer()
  tokenizer = Tokenizer.from_file(tokenizerPath)

  stories = loadStoriesFromJsonl(dataPath, maxStories=maxStories)
  trainStories, validationStories, testStories = splitStories(stories, seed=682)

  wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"]
  wikiPassages = [line.strip() for line in wiki if line.strip() and not line.strip().startswith("=")]

  corpora = {"TinyStories": testStories, "WikiText-103": wikiPassages}

  for name, passages in corpora.items():
    passages = [cleanText(p) for p in passages[:numPassages]]
    numChars = sum(len(p) for p in passages)

    morphData = [encode(tokens, morphToID) for tokens in morphizer.tokenize(passages)]
    bpeData = [encode(tokens, bpeToID) for tokens in tokenizeStories(passages, tokenizer)]

    # divide by characters, not tokens, so both tokenizers are on the same scale
    morphBPC = totalLoss(morphModel, morphData, contextSize, device) / (numChars * math.log(2))
    bpeBPC = totalLoss(bpeModel, bpeData, contextSize, device) / (numChars * math.log(2))

    morphUnk = sum(d.count(morphToID["<unk>"]) for d in morphData) / sum(len(d) for d in morphData)
    bpeUnk = sum(d.count(bpeToID["<unk>"]) for d in bpeData) / sum(len(d) for d in bpeData)

    print(name)
    print("  morph BPC:", round(morphBPC, 3), " unknown tokens:", round(100 * morphUnk, 2), "%")
    print("  bpe BPC:  ", round(bpeBPC, 3), " unknown tokens:", round(100 * bpeUnk, 2), "%")

if __name__ == "__main__":
  main()