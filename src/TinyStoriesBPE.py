import nltk
#nltk.download("punkt_tab")
import random
from collections import Counter, defaultdict
import heapq

type Merge = tuple[str, str]

from nltk.tokenize import sent_tokenize

class Tokenizer:
  
  def __init__(self, tokens: list[list[str]], num_merges = 0):
    self.tokens: list[list[str]] = tokens
    self.merges: list[Merge] = []
    self.candidates: Counter[Merge] = Counter()
    self.sample_index: dict[Merge, set[int]] = defaultdict(set) # which merges appear in which samples? this speeds things up a lot
    
    #self.vocab = set()
    #self.id_to_token: dict[int, str] = {}
    #self.token_to_id: dict[str, int] = {}
    #self.merge_index: dict[Merge, int] = {}
    
    for t, sample in enumerate(self.tokens):
      for i in range(len(sample) - 1):
        prev, curr = sample[i], sample[i+1]
        self.increment_candidate((prev, curr), t)
    
    for _ in range(num_merges):
      self.merge()

    self.vocab = {t for sample in self.tokens for t in sample}
    self.vocab.add("<unk>")
    self.vocab.add("<s>")
    self.vocab.add("</s>")
    
    self.id_to_token = {id:token for id, token in enumerate(self.vocab)}
    self.token_to_id = {token:id for id, token in enumerate(self.vocab)}
    self.merge_index = {merge:index for index, merge in enumerate(self.merges)}
  
  #def pairs(self):
  #  for sample in self.tokens:
  #    for i in range(1, len(sample)):
  #      prev = sample[i-1]
  #      curr = sample[i]
  #      yield (prev, curr)
  def increment_candidate(self, m: Merge, t: int):
    self.candidates[m] += 1
    self.sample_index[m].add(t)
  def decrement_candidate(self, m: Merge, t: int):
    self.candidates[m] -= 1
    if self.candidates[m] <= 0:
      self.candidates.pop(m)
      self.sample_index.pop(m)
  #def get_rank(self, merge: Merge) -> int | None:
  #  return self.merge_index[merge]

  def tokenize_sentences(self, text: str) -> list[str]:
    
    sentences = sent_tokenize(text)
    sentences = [self.tokenize_str(s) for s in sentences]
    tokens = []
    for sentence in sentences:
      tokens.append("<s>")
      tokens.extend(sentence)
      tokens.append("</s>")

    return tokens
  
  def tokenize_str(self, text: str) -> list[str]:
    return self.tokenize_list(list(text))

  def tokenize_list(self, tokens: list[str]) -> list[str]:

    n = len(tokens)
    if n < 2:
      return tokens

    heap = []
    
    seq: list = list(tokens)
    prev = [i - 1 for i in range(n)]
    next = [i + 1 for i in range(n)]
    next[-1] = -1
    
    def push(i: int):
      j = next[i]
      if j != -1:
        a, b = seq[i], seq[j]
        rank = self.merge_index.get((a, b))
        if rank is not None:
          heapq.heappush(heap, (rank, i, a, b))
    
    for i in range(len(tokens) - 1):
      push(i)

    while heap:
      _rank, i, a, b = heapq.heappop(heap)
      j = next[i]

      # skip this merge, it's been invalidated
      if j == -1 or seq[i] != a or seq[j] != b:
        continue

      seq[i] = a + b
      seq[j] = None # mark removed
      
      k = next[j]
      next[i] = k
      if k != -1:
        prev[k] = i
    
      if prev[i] != -1:
        push(prev[i])
      push(i)
    
    return [t for t in seq if t is not None]
  
  def merge(self) -> None:

    if not self.candidates:
      print("no valid merge possible")
      return 
    
    merge = self.candidates.most_common(1)[0][0]
    merged = merge[0] + merge[1]
    print("merge =", merge)

    for t in self.sample_index[merge]:
      sample: list[str] = self.tokens[t]
      result: list[str] = []
      i = 0
      while i < len(sample):
        prev = result[-1] if i > 0 else None
        curr = sample[i]
        next = sample[i+1] if i < len(sample) - 1 else None
        
        if (curr, next) == merge:
          if prev == merged: # two merges in a row; freaky case
            self.decrement_candidate((merge[1], merge[0]), t)
            self.increment_candidate((prev, merged), t)
          elif prev is not None:
            self.decrement_candidate((prev, merge[0]), t)
            self.increment_candidate((prev, merged), t)
          
          result.append(merged)
          i += 2
        else:
          if prev == merged:
            self.decrement_candidate((merge[1], curr), t)
            self.increment_candidate((prev, curr), t)
          
          result.append(curr)
          i += 1
      
      self.tokens[t] = result
    
    self.merges.append(merge)
    self.candidates.pop(merge)
  
  def token_counts(self) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in self.tokens:
      for token in sample:
        counts[token] = 1 + counts.get(token, 0)
    return counts
  def unique_tokens(self) -> set[str]:
    tokens = set()
    for sample in self.tokens:
      for token in sample:
        tokens.add(token)
    return tokens
  def vocab_size(self) -> int:
    return len(self.unique_tokens())

  def encode(self, tokens: list[str]) -> list[int]:
    unk = self.token_to_id["<unk>"]
    return [self.token_to_id.get(token, unk) for token in tokens]
  def decode(self, ids: list[int]) -> list[str]:
    return [self.id_to_token.get(id, "<unk>") for id in ids]