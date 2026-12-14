# CSCI 682
# Small Language Model Skeleton

from pathlib import Path
# for importing the data for training
import numpy as np
import matplotlib.pyplot as plt
import torch
from Transformer import TransformerLM
from TinyStoriesPipeline import genBatch, splitStories, sentenceSplitStories, toyStories, loadStoriesFromJsonl, tokenizeStories
from TinyStoriesBPE import Tokenizer

########################
### Data Preparation ###
########################
#stories - list of strings - story text
#numMerges - int - number of BPE merges
#bpeTrainStories - int or None - number of training stories to use for BPE
#trainStoryLimit - int or None - number of training stories to keep
#return - encoded training data, encoded validation data, and token maps
def prepData(stories: list[str], numMerges: int):
  
  trainStories, validationStories, testStories = splitStories(stories)
  print(f"training stories: {len(trainStories)}")
  print(f"validation stories: {len(validationStories)}")
  print(f"test stories: {len(testStories)}")
  
  tokenizer = Tokenizer([list(sentence) for sentence in sentenceSplitStories(trainStories)], numMerges)
  
  train_tokens = [tokenizer.tokenize_sentences(story) for story in trainStories]
  validation_tokens = [tokenizer.tokenize_sentences(story) for story in validationStories]
  test_tokens = [tokenizer.tokenize_sentences(story) for story in testStories]
  
  # encodes each token in the training set
  train_ids = [tokenizer.encode(sample) for sample in train_tokens]
  validation_ids = [tokenizer.encode(sample) for sample in validation_tokens]
  
  return tokenizer, train_ids, validation_ids

#####################################
### Model Training and Evaluation ###
#####################################
@torch.no_grad()
#model - TransformerLM - language model to evaluate
#data - list of lists of ints - encoded token sequences
#batchSize - int - number of examples per batch
#contextSize - int - context length
#evalIters - int - number of batches to average over
#device - torch device - device on which tensors should be stored
#return - float - average loss over sampled batches
def estimateLoss(model: TransformerLM, data: list[list[int]], batchSize: int, contextSize: int, evalIters: int, device: torch.device) -> float:
  rng = np.random.default_rng()
  # TransformerLM is a subclass of Torch
  # so the eval method is coming from that.
  model.eval()

  # keeps track of the losses for every
  # run of the model
  losses: list[float] = []
  for _ in range(evalIters):
    Xnp, Ynp = genBatch(data, batchSize, contextSize, rng)
    X = torch.tensor(Xnp, dtype=torch.long, device=device)
    Y = torch.tensor(Ynp, dtype=torch.long, device=device)
    _, loss = model(X, Y)
    losses.append(loss.item())

  model.train()

  return float(np.mean(losses))

#model - TransformerLM - language model to train
#trainData - list of lists of ints - encoded training sequences
#validationData - list of lists of ints - encoded validation sequences
#steps - int - number of parameter updates
#batchSize - int - number of examples per batch
#contextSize - int - context length
#learningRate - float - optimizer learning rate
#device - torch device - device on which tensors should be stored
#evalInterval - int - number of updates between loss estimates
#evalIters - int - number of batches to average for validation loss
#return - list of dicts - training and validation losses over time
def train(model: TransformerLM, trainData: list[list[int]], validationData: list[list[int]], steps: int, batchSize: int, contextSize: int, learningRate: float, device: torch.device, evalInterval: int = 100, evalIters: int = 5) -> list[dict[str, float]]:
  optimizer = torch.optim.AdamW(model.parameters(), lr=learningRate)
  rng = np.random.default_rng(123)
  history: list[dict[str, float]] = []

  for step in range(steps):
    Xnp, Ynp = genBatch(trainData, batchSize, contextSize, rng)
    X = torch.tensor(Xnp, dtype=torch.long, device=device)
    Y = torch.tensor(Ynp, dtype=torch.long, device=device)

    _, loss = model(X, Y)

    # clears the left over gradients
    optimizer.zero_grad()
    # backpropagates the loss to update the
    # weights to better conform to what was
    # actually expected
    loss.backward()
    # uses the back prop
    # to actually apply
    # the update to the weights
    optimizer.step()

    if step == 0 or (step + 1) % evalInterval == 0:
      validationLoss = estimateLoss(model, validationData, batchSize, contextSize, evalIters, device)
      
      # step + 1 because it
      # starts at 0
      #
      # loss.item() because loss
      # is a tensor, and by taking
      # item it returns the float value
      history.append({
        "step": step + 1,
        "train_loss": loss.item(),
        "validation_loss": validationLoss,
      })

      print(f"step {step + 1}: train loss {loss.item():.4f}, validation loss {validationLoss:.4f}")

  return history

#history - list of dicts - training and validation losses over time
#outFile - str - file where the plot should be saved
def plotLosses(history: list[dict[str, float]], outFile: str) -> None:
  steps = [item["step"] for item in history]
  trainLosses = [item["train_loss"] for item in history]
  validationLosses = [item["validation_loss"] for item in history]

  plt.figure(figsize=(7, 5))
  plt.plot(steps, trainLosses, marker="o", label="training loss")
  plt.plot(steps, validationLosses, marker="o", label="validation loss")
  plt.xlabel("update step")
  plt.ylabel("loss")
  plt.legend()
  plt.tight_layout()
  plt.savefig(outFile, dpi=200)
  plt.close()

#model - TransformerLM - trained language model
#tokenToID - dict - map from tokens to integer ids
#idToToken - dict - map from integer ids to tokens
#device - torch device - device on which tensors should be stored
#maxNewTokens - int - number of tokens to generate
#return - list of strings - decoded generated tokens
def generateSample(model: TransformerLM, startId: int, device: torch.device, maxNewTokens: int = 50, temperature: float = 1.0) -> list[int]:
  #startID = tokenToID["<s>"]
  idx = torch.tensor([[startId]], dtype=torch.long, device=device)

  # for inference
  # when a back prop
  # is not needed after the result
  with torch.no_grad():
    generated = model.generate(idx, max_new_tokens=maxNewTokens, temperature=temperature)

  # gets the ids that were predicted
  # to come after the given token
  ids = generated[0].tolist()

  # takes the ids and converts them into
  # string tokens to forumlate the text
  return ids

#tokens - list of strings - generated BPE tokens
#return - string - generated text
def formatSample(tokens: list[str]) -> str:
  text = "".join(token for token in tokens if token != "<s>")
  text = text.replace("</w>", "") #remove end of word tokens
  text = text.replace("</s>", "\n") #replace end of sentence tokens with newlines
  return text.strip()

##################
### Shape Test ###
##################
def runShapeTest() -> None:
  torch.manual_seed(123)
  B = 2
  T = 4
  vocabSize = 10
  contextSize = 8
  nEmbed = 8
  nHead = 2
  nLayer = 1
  maxNewTokens = 3

  model = TransformerLM(vocab_size=vocabSize,
                        context_size=contextSize,
                        n_embed=nEmbed,
                        n_head=nHead,
                        n_layer=nLayer)
  idx = torch.randint(0, vocabSize, (B, T))
  targets = torch.randint(0, vocabSize, (B, T))

  tokenEmbeddings = model.token_embedding(idx)
  positionIDs = torch.arange(T)
  positionEmbeddings = model.position_embedding(positionIDs)
  x = tokenEmbeddings + positionEmbeddings
  afterBlocks = model.blocks(x)
  afterLn = model.ln(afterBlocks)
  logits = model.lm_head(afterLn)
  _, loss = model(idx, targets)
  generated = model.generate(idx, max_new_tokens=maxNewTokens)

  print("Transformer shape test")
  print(f"input token ids:        {tuple(idx.shape)}")
  print(f"token embeddings:       {tuple(tokenEmbeddings.shape)}")
  print(f"position ids:           {tuple(positionIDs.shape)}")
  print(f"position embeddings:    {tuple(positionEmbeddings.shape)}")
  print(f"combined embeddings:    {tuple(x.shape)}")
  print(f"after Transformer blocks: {tuple(afterBlocks.shape)}")
  print(f"after final LayerNorm:  {tuple(afterLn.shape)}")
  print(f"logits:                 {tuple(logits.shape)}")
  print(f"loss:                   {tuple(loss.shape)}")
  print(f"generated token ids:    {tuple(generated.shape)}")

############
### Main ###
############
def main() -> None:
  torch.manual_seed(123)
  device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

  dataPath = str(Path(__file__).resolve().parents[1] / "data" / "tinyStories.jsonl")
  maxStories: int = 200000
  trainStories: int | None = None
  numMerges = 500
  steps = 20000
  batchSize = 32
  contextSize = 128
  nEmbed = 256
  nHead = 4
  nLayer = 4
  learningRate = 1e-3
  evalInterval = 1000
  evalIters = 5
  plotPath = str(Path(__file__).resolve().parents[1] / "plots" / "bpe_loss500.png")
  modelPath = str(Path(__file__).resolve().parents[1] / "models" / "bpe_model500.pt")
  Path(plotPath).parent.mkdir(exist_ok=True)
  Path(modelPath).parent.mkdir(exist_ok=True)
  maxNewTokens = 50
  numSamples = 5
  temperature = 0.8

  # Check tensor shapes through the TransformerLM architecture
  if False: runShapeTest()

  # Load stories, print split sizes, and encode stories as token IDs
  if True:
    stories = loadStoriesFromJsonl(dataPath, maxStories=maxStories)
    tokenizer, trainData, validationData = prepData(stories, numMerges=numMerges)

  # Set up the Transformer model
  if True:
    model = TransformerLM(vocab_size=len(tokenizer.vocab),
                          context_size=contextSize,
                          n_embed=nEmbed,
                          n_head=nHead,
                          n_layer=nLayer).to(device)

    print(f"device: {device}")
    print(f"vocabulary size: {len(tokenizer.vocab)}")
    print(f"encoded training stories: {len(trainData)}")
    print(f"encoded validation stories: {len(validationData)}")

  # Train the model
  if True:
    history = train(model,
                    trainData,
                    validationData,
                    steps=steps,
                    batchSize=batchSize,
                    contextSize=contextSize,
                    learningRate=learningRate,
                    device=device,
                    evalInterval=evalInterval,
                    evalIters=evalIters)

    plotLosses(history, plotPath)

    torch.save({"model": model.state_dict(),
                "tokenToID": tokenizer.token_to_id,
                "idToToken": tokenizer.id_to_token,
                "settings": {"context_size": contextSize,
                             "n_embed": nEmbed,
                             "n_head": nHead,
                             "n_layer": nLayer}}, modelPath)

  # Generate samples from the trained model
  if True:
    for i in range(numSamples):
      print(f"sample {i + 1}:")
      sample = generateSample(model,
                              startId=tokenizer.token_to_id["<s>"],
                              device=device,
                              maxNewTokens=maxNewTokens,
                              temperature=temperature)
      print(formatSample(tokenizer.decode(sample)))
  
  


if __name__ == "__main__":
  main()