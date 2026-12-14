import json
import re
import tarfile
from pathlib import Path
from morphseg import MorphemeSegmenter
from nltk.tokenize import sent_tokenize

class Morphizer:
  def __init__(self):
    self.dataPath = Path(__file__).resolve().parents[1] / "data"
    self.dataPath.mkdir(parents=True, exist_ok=True)
    self.archivePath = self.dataPath / "datasets.tar.gz"
    self.encoderPath = self.dataPath / "dictionary.json"
    self.decoderPath = self.dataPath / "revdictionary.json"
    self.morphemePiecePath = self.dataPath / "morphemepiece.tsv"
    self.encoder = {}
    self.decoder = {}

    self.ensureDatasets()

    if self.encoderPath.exists() and self.decoderPath.exists(): 
      self.encoder = json.loads(self.encoderPath.read_text())
      self.decoder = json.loads(self.decoderPath.read_text())
    else: self.buildCoders()
    
    self.morphs = set()
    for pieces in self.encoder.values():
      if len(pieces) > 1:
        for piece in pieces:
          self.morphs.add(piece)
    self.segmenter = None

  # Extract tar in data folder
  def ensureDatasets(self):
    if not self.encoderPath.exists() and not self.morphemePiecePath.exists() and self.archivePath.exists():
      with tarfile.open(self.archivePath, "r:gz") as tar:
        tar.extractall(path=self.dataPath, filter="data")

  # Build the Encoder and Decoder from the database
  def buildCoders(self):
    for line in self.morphemePiecePath.read_text(encoding="utf-8").splitlines():
      word, morphs = line.split("\t")
      self.encoder[word] = morphs.split(" ")
    for a, b in self.encoder.items():
      key = " ".join(b)
      if key not in self.decoder:
        self.decoder[key] = a
    self.save()

  # Send non-database words to the MorphemeSegmenter
  def handleUndefined(self, word):
    if self.segmenter is None: self.segmenter = MorphemeSegmenter("en")
    pieces = []
    for segment in self.segmenter.segment(word, show_progress=False):
      for piece in segment:
        if piece.strip(): pieces.append(piece.strip())
    if not pieces: return [word]
    return pieces

  # Save the encoder and decoder dictionaries
  def save(self):
    self.encoderPath.write_text(json.dumps(self.encoder))
    self.decoderPath.write_text(json.dumps(self.decoder))

  # Split a word into its morphemes
  def splitWord(self, word):
    if word.lower() not in self.encoder:
      self.encoder[word.lower()] = self.handleUndefined(word.lower())
      if " ".join(self.encoder[word.lower()]) not in self.decoder: self.decoder[" ".join(self.encoder[word.lower()])] = word.lower()
    if "".join(self.encoder[word.lower()]) != word.lower():
      pieces = list(self.encoder[word.lower()])
      if word[0].isupper(): pieces[0] = pieces[0].capitalize()
      return pieces
    pieces = []
    start = 0
    for piece in self.encoder[word.lower()]:
      pieces.append(word[start:start + len(piece)])
      start += len(piece)
    return pieces

  # Recombine a word from its morphemes
  def recombineWord(self, morphs):
    key = " ".join(morphs)
    if key in self.decoder:
      return self.decoder[key]
    else:
      return "".join(morphs)

  # Maps contractions to their dictionary forms when possible (keeps them as tokens otherwise)
  def handleContraction(self, word):
    root, contraction = word.rsplit("'", 1)
    contraction = contraction.lower()
    split = self.handleContraction if "'" in root else self.splitWord

    # Ambiguous contractions are kept as tokens
    if word.lower() == "ain't": return ["ain't"]
    if contraction in ("s", "d"): return split(root) + ["'" + contraction]

    # Distinct contractions are mapped to their full forms
    if contraction == "t" and root.lower().endswith("n"):
      root = {"ca": "can", "wo": "will", "sha": "shall"}.get(root[:-1].lower(), root[:-1])
      contraction = "not"
    else: contraction = {"ll": "will", "ve": "have", "re": "are", "m": "am"}.get(contraction)
    if contraction is None: return self.splitWord(word)
    return split(root) + [" "] + self.splitWord(contraction)

  # Tokenizes a list of texts
  def tokenize(self, texts):
    tokenized = []
    for text in texts:
      tokens = []
      for sent in sent_tokenize(text):
        tokens.append('<s>')
        for word, remaining in re.findall(r"([A-Za-z]+(?:'[A-Za-z]+)*)|(.)", sent, flags=re.DOTALL):
          if "'" in word: tokens += self.handleContraction(word)
          elif word: tokens += self.splitWord(word)
          else: tokens.append(remaining)
        tokens.append('</s>')
      tokenized.append(tokens)
    self.save()
    return tokenized
  