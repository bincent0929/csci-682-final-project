

from Morphizer import Morphizer
from pathlib import Path



m = Morphizer()
output_path = m.dataPath / "duplicates"

matches: dict[tuple[str], list[str]] = {}

for word, morphs in m.encoder.items():
  key = tuple(morphs)
  if key in matches:
    matches[key].append(word)
  else:
    matches[key] = [word]

output = []
for key, words in matches.items():
  if len(words) > 1:
    output.append("|".join(words))

output_path.write_text("\n".join(output))

