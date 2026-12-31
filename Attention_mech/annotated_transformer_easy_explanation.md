# The Annotated Transformer — Complete Beginner's Guide

Written for: a complete beginner who has not seen Transformers or PyTorch before.
Covers **all** of `AnnotatedTransformer.ipynb` (cells 0–123), in the same order as the notebook.

> **How to read this:** Every section has (1) the idea in plain words, (2) a real-life comparison, (3) the code explained line by line. If a word is new, check the [Glossary](#glossary) at the end.

---

## Table of contents

0. [Before you start: Python/PyTorch basics](#0-before-you-start-pythonpytorch-basics)
1. [The goal of the notebook](#1-the-goal-of-the-notebook)
2. [Setup cells](#2-setup-cells-cells-3-6)
3. [Part 1: Model architecture](#part-1-model-architecture)
4. [Part 2: Training](#part-2-training)
5. [A first example: the copy task](#a-first-example-the-copy-task)
6. [Part 3: A real translation example](#part-3-a-real-translation-example)
7. [Extras and results](#extras-and-results)
8. [Attention visualisation](#attention-visualisation)
9. [Full picture and glossary](#the-full-picture-in-one-diagram)

---

## 0. Before you start: Python/PyTorch basics

You need only these ideas.

**Tensor** = a box of numbers (like a list, a table, or a stack of tables). PyTorch's main data type.

| Name | Looks like | Shape |
|---|---|---|
| scalar | `5` | `()` |
| vector | `[1, 2, 3]` | `(3,)` |
| matrix | `[[1,2],[3,4]]` | `(2, 2)` |
| 3-D tensor | a stack of matrices | `(batch, rows, cols)` |

**Shape** = the size of each dimension. In this notebook a sentence batch usually has shape `(batch, sentence_length, 512)`:
- `batch` — how many sentences at once,
- `sentence_length` — number of words,
- `512` — numbers describing each word.

**`nn.Module`** = PyTorch's building block for a neural network piece. Every class in this notebook inherits from it.

**`__init__` vs `forward`:**
- `__init__` runs once when you create the object — it **builds** the parts.
- `forward` runs every time data goes in — it **uses** the parts. You call `layer(x)`, not `layer.forward(x)`.
- `__init__` is a Python built-in name. `forward` is a PyTorch convention: PyTorch looks for a method with exactly that name.

**`nn.Linear(a, b)`** = a layer that turns a vector of size `a` into a vector of size `b` using learnable numbers (weights). The basic "learning" unit.

**Learning (training)** = guess → measure how wrong the guess is (**loss**) → nudge the weights to be less wrong (**backward + optimizer step**) → repeat many times.

---

## 1. The goal of the notebook

Build and train a **Transformer** from the paper *"Attention Is All You Need"* (2017). It translates a sentence from one language to another (German → English here).

Old translation models read words **one by one** (slow, forgets long sentences). The Transformer looks at **all words at once** and lets each word "pay attention" to the other words that matter. That's the "attention" idea.

---

## 2. Setup cells (cells 3–6)

Preparation only; no Transformer logic.

- **pip install / spacy download** – install libraries and language tools (tokenizers for German `de_core_news_sm` and English `en_core_web_sm`).
- **Imports** – `torch` (deep learning), `math`, `copy`, `time`, `pandas` + `altair` (charts), `DataLoader` (feeds data), `spacy` (splits sentences into words), `datasets` (downloads data), `DDP/mp/dist` (multi-GPU training).
- `RUN_EXAMPLES = True` – a switch to enable/disable demo cells.
- **Helpers:**
  - `show_example(fn)` / `execute_example(fn)` – run a demo function only when in notebook mode.
  - `DummyOptimizer`, `DummyScheduler` – "do-nothing" stand-ins used when we only *evaluate* (no learning).

Cells 7–9 (and 12) are the paper's text: *why* attention is better than convolutions/RNNs (any two positions are connected in a constant number of steps), and a description of the encoder-decoder idea.

---

# Part 1: Model Architecture

## The big picture

Think of a **translation office with two employees:**

- **Encoder = the reader.** Reads the German sentence, writes detailed notes (**memory**).
- **Decoder = the writer.** Looks at the notes and writes the English sentence **one word at a time**, each new word using the words already written (**auto-regressive**).

```
German sentence ─► [Embedding+Position] ─► ENCODER ─► memory (notes)
                                                         │
English so far ─► [Embedding+Position] ─► DECODER ◄──────┘
                                              │
                                          GENERATOR
                                              │
                                  probability of each next word
```

---

## `EncoderDecoder` (cell 13) — the whole machine

```python
class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        ...
    def forward(self, src, tgt, src_mask, tgt_mask):
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)
    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)
    def decode(self, memory, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)
```

It just **connects five parts** it is handed:
| Part | Job |
|---|---|
| `src_embed` | turn source words into numbers (+ position info) |
| `encoder` | build the notes (memory) |
| `tgt_embed` | turn target words into numbers |
| `decoder` | write using notes |
| `generator` | convert to word probabilities |

`encode` = source → memory. `decode` = (memory + target so far) → decoder output. `forward` does both in order.

**What are `src`, `tgt`, masks?**
- `src` = the source sentence as numbers (e.g. `[5, 82, 17, 3]` — each number is a word's ID).
- `tgt` = the target sentence so far.
- Masks = grids saying which positions may be looked at (explained below).

---

## `Generator` (cell 14) — the word picker

```python
self.proj = nn.Linear(d_model, vocab)
forward: log_softmax(self.proj(x), dim=-1)
```
- Decoder output for each position is a vector of 512 numbers.
- `Linear(512 → vocab)` makes one score per word in the vocabulary (e.g. 10,000 scores).
- `log_softmax` turns scores into **log-probabilities** (they'd sum to 1 as normal probabilities). The biggest one is the predicted word.

*Like a quiz show: the model gives a score to every possible answer, then softmax converts scores into "% chance of being right".*

---

## Encoder and Decoder stacks

Cell 15 says: both encoder and decoder are a **stack of N = 6 identical layers**. (Cell 16 is the architecture picture.)

### `clones` (cell 18) — photocopier
```python
def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])
```
Makes N **independent copies** (`deepcopy` copies the weights too, so each layer learns separately). Like making 6 copies of one floor plan to build a 6-floor building. `ModuleList` is a PyTorch list that registers each copy as part of the model.

### `Encoder` (cell 19)
```python
self.layers = clones(layer, N)
self.norm = LayerNorm(layer.size)
forward:  for layer in self.layers: x = layer(x, mask)
          return self.norm(x)
```
Pass the data through layer 1, then layer 2, … layer 6, then one final tidy-up (`LayerNorm`). Each round the understanding gets richer.

### `LayerNorm` (cell 21) — keeping numbers tidy
```python
self.a_2 = nn.Parameter(torch.ones(features))   # learnable scale
self.b_2 = nn.Parameter(torch.zeros(features))  # learnable shift
forward:
    mean = x.mean(-1, keepdim=True)
    std  = x.std(-1, keepdim=True)
    return self.a_2 * (x - mean) / (std + self.eps) + self.b_2
```
- Numbers inside a deep network can drift to huge/tiny values, making learning unstable.
- For **each word's 512 numbers**: subtract their average, divide by their spread → mean 0, spread 1. Then the model may rescale (`a_2`) and shift (`b_2`) with learnable numbers.
- `-1` = last dimension (the 512 features). `keepdim=True` keeps the shape friendly for the next arithmetic step.
- `eps` (tiny number) prevents division by zero.
- `nn.Parameter` = "this tensor is learnable".

*Like converting exam scores to a common scale so they can be compared.*

Tiny example: `[2,4,6,8]` → mean 5, std ≈ 2.58 → `[-1.16, -0.39, 0.39, 1.16]`.

### `SublayerConnection` (cell 23) — "do the work, but keep the original"
```python
def forward(self, x, sublayer):
    return x + self.dropout(sublayer(self.norm(x)))
```
In order: **normalise** `x` → run the **sublayer** (attention or feed-forward) → **dropout** → **add back the original `x`**.

- `x + ...` is a **residual connection**: the layer only adds an improvement instead of replacing the input. It stops information getting lost and makes deep networks trainable.
- **Dropout** randomly switches off some numbers during training so the model doesn't memorise.
- Note: the paper does `LayerNorm(x + sublayer(x))` (norm last). This code puts the norm **first** — a common variant, which is why `Encoder`/`Decoder` add one extra `LayerNorm` at the end.

### `EncoderLayer` (cell 25) — one round of "reading"
```python
self.sublayer = clones(SublayerConnection(size, dropout), 2)
forward:
    x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
    return self.sublayer[1](x, self.feed_forward)
```
Two steps:
1. **Self-attention** – each word looks at all words in the sentence (`x, x, x` = query, key, value all from the same sentence).
2. **Feed-forward** – each word is processed individually.

Why `lambda`? `SublayerConnection` calls `sublayer(one_input)`, but attention needs 4 inputs. The lambda packages the extra inputs.

### `Decoder` (cell 27)
Same as `Encoder` but also passes `memory`, `src_mask`, `tgt_mask` to each layer.

### `DecoderLayer` (cell 29) — one round of "writing"
Three steps:
1. **Masked self-attention** – look at target words so far (not future ones).
2. **Source (cross) attention** – `self.src_attn(x, m, m, src_mask)`: **queries come from the decoder, keys/values come from the encoder memory**. This is where the writer consults the reader's notes — *translation happens here*.
3. **Feed-forward**.

### `subsequent_mask` (cell 31) — "no peeking at the answer"
```python
attn_shape = (1, size, size)
mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(torch.bool)
return mask == 0
```
During training we feed the full English sentence at once, but word 3 must not see words 4, 5, 6 (it's cheating; it couldn't at real translation time).
- `torch.triu(..., diagonal=1)` = the upper triangle *above* the diagonal (the "future"), marked 1.
- `== 0` flips: `True` = allowed to see.

For size 4 (row = current word, column = word it may look at):
```
T F F F
T T F F
T T T F
T T T T
```
`example_mask` (cell 33) draws this as a picture.

---

## Attention — the heart of the Transformer

### Idea in plain words
For each word, attention answers: **"Which other words should I focus on to understand myself better?"**

Example: *"The animal didn't cross the street because **it** was too tired."* To understand "it", attention gives high weight to "animal".

### Query, Key, Value — the library analogy
- **Query (Q)** = what you're looking for ("books about cooking").
- **Key (K)** = the label on each book's spine.
- **Value (V)** = the actual content of each book.

You compare your query with every key (how well does it match?), turn the matches into percentages, and take a **weighted mix of the values**. High match → that value contributes more.

### The formula (cell 35)
```
Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V
```

### `attention` function (cell 36), line by line
```python
def attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn
```

1. `d_k` = size of each query vector (64 in the base model).
2. `scores = Q · Kᵀ / √d_k` – how well each query matches each key. Result: a table with one row per query word, one column per key word.
   - **Why divide by √d_k?** Dot products of big vectors get large; large numbers make softmax extremely "sharp" (one winner, nearly 0 elsewhere), so learning stalls. Dividing keeps them moderate (cell 37).
3. **Mask:** `masked_fill(mask == 0, -1e9)` – wherever the mask says "not allowed" (padding or future word), put a huge negative number. After softmax, `e^(−1e9) ≈ 0`, so that position gets **zero weight**.
4. `softmax` – turn each row of scores into percentages that add up to 1 (the **attention weights**).
5. `dropout` – optional random zeroing during training.
6. `weights · V` – the weighted mix of values = the output. Also returns the weights (`p_attn`) so they can be visualised later.

**Tiny numeric example** (one query, three words):
- scores `[2.0, 1.0, 0.1]` → softmax ≈ `[0.66, 0.24, 0.10]`
- output = 66% of word-1's value + 24% of word-2's + 10% of word-3's.

### Multi-head attention (cells 39–40)
**Why?** One attention can focus on only one kind of relationship at a time. With **8 heads**, each head can learn something different (one tracks grammar, another tracks "who does what", another tracks nearby words…). Like 8 people reading the same sentence, each with a different question, then pooling their findings.

How: split the 512 numbers into 8 groups of 64 (`d_k = 512 / 8`). Each head does attention on its own 64 numbers; then results are glued back together.

```python
class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        assert d_model % h == 0
        self.d_k = d_model // h          # 64
        self.h = h                       # 8
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)
```
- `assert d_model % h == 0` – 512 must divide evenly by 8.
- `self.linears` – **4** linear layers: one each for Q, K, V projections, plus one final output layer.
- `self.attn` – stores the latest attention weights (for visualisation).

```python
def forward(self, query, key, value, mask=None):
    if mask is not None:
        mask = mask.unsqueeze(1)           # same mask for every head
    nbatches = query.size(0)

    # 1) project, then split into heads
    query, key, value = [
        lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
        for lin, x in zip(self.linears, (query, key, value))
    ]
    # 2) attention on all heads at once
    x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)
    # 3) glue heads back together + final linear
    x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
    return self.linears[-1](x)
```

**Shape journey** (batch B, length L, 512 = 8 × 64):
| Step | Shape |
|---|---|
| input | `(B, L, 512)` |
| `lin(x)` | `(B, L, 512)` |
| `.view(B, -1, 8, 64)` | `(B, L, 8, 64)` — split 512 into 8 heads of 64 |
| `.transpose(1, 2)` | `(B, 8, L, 64)` — heads become a batch-like dimension |
| attention | `(B, 8, L, 64)` |
| `.transpose(1, 2)` | `(B, L, 8, 64)` |
| `.contiguous().view(B, L, 512)` | `(B, L, 512)` — heads glued |
| last linear | `(B, L, 512)` |

(`unsqueeze(1)` adds a dimension so the mask broadcasts across the 8 heads. `contiguous()` makes memory layout tidy so `.view` works. `del query/key/value` frees memory.)

### Three uses of attention in the model (cell 41)
| Where | Q from | K, V from | Purpose |
|---|---|---|---|
| Encoder self-attention | encoder | encoder | words understand each other in the source |
| Decoder self-attention (masked) | decoder | decoder | target words see only earlier target words |
| Decoder cross-attention | decoder | encoder memory | target words look at source words |

---

## `PositionwiseFeedForward` (cells 42–43)

```python
self.w_1 = nn.Linear(d_model, d_ff)   # 512 → 2048
self.w_2 = nn.Linear(d_ff, d_model)   # 2048 → 512
forward: self.w_2(self.dropout(self.w_1(x).relu()))
```
After attention has mixed information **between** words, this step thinks about **each word on its own**: expand 512 → 2048, apply `relu` (set negatives to 0, adds non-linearity so the network can learn complex patterns), compress back to 512. "Position-wise" = the same mini-network is applied to every word separately.

*Attention = a group discussion; feed-forward = each person thinking privately about what they heard.*

---

## `Embeddings` (cells 44–45) — words to numbers

```python
self.lut = nn.Embedding(vocab, d_model)
forward: self.lut(x) * math.sqrt(self.d_model)
```
- Computers can't use words, only numbers. Each word has an ID (e.g. "cat" = 57).
- `nn.Embedding` is a lookup table (`lut`): ID → a learnable vector of 512 numbers. Similar words end up with similar vectors after training.
- Multiplied by `√512` to make the embeddings large enough compared to the positional encodings added next.

---

## `PositionalEncoding` (cells 46–50) — telling the model word order

**Problem:** Attention looks at all words at once, so "dog bites man" and "man bites dog" would look the same! We must inject each word's **position**.

**Solution:** add a unique pattern of numbers to each position, made from sine and cosine waves of different speeds:
```
PE(pos, 2i)   = sin(pos / 10000^(2i/512))
PE(pos, 2i+1) = cos(pos / 10000^(2i/512))
```
*Like a clock with many hands rotating at different speeds: the combination of hand positions is unique for each moment.* Early dimensions wave fast, later ones slowly.

```python
pe = torch.zeros(max_len, d_model)                  # table: 5000 positions × 512
position = torch.arange(0, max_len).unsqueeze(1)    # [[0],[1],[2],...]
div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
pe[:, 0::2] = torch.sin(position * div_term)        # even columns
pe[:, 1::2] = torch.cos(position * div_term)        # odd columns
pe = pe.unsqueeze(0)
self.register_buffer("pe", pe)
```
- `div_term` is just `1 / 10000^(2i/d_model)` computed with exp/log for numerical stability.
- `0::2` = every second column starting at 0 (even); `1::2` = odd columns.
- `register_buffer` = store the table with the model (saved/moved to GPU with it) but **not learnable**.

```python
def forward(self, x):
    x = x + self.pe[:, : x.size(1)].requires_grad_(False)
    return self.dropout(x)
```
Add the first `L` rows of the table to the embeddings (same size, so adding works), then dropout.

`example_positional` (cell 49) plots a few dimensions as wavy lines. Cell 50: learned positions worked equally well, but sine waves may handle longer sentences than seen in training.

---

## `make_model` (cells 51–52) — assembling everything

```python
def make_model(src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)
    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
        nn.Sequential(Embeddings(d_model, src_vocab), c(position)),
        nn.Sequential(Embeddings(d_model, tgt_vocab), c(position)),
        Generator(d_model, tgt_vocab),
    )
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model
```
- **Hyperparameters:** `N=6` layers, `d_model=512` vector size, `d_ff=2048` feed-forward width, `h=8` heads, `dropout=0.1`.
- `c(attn)` = a fresh copy, so every place that uses attention has its own weights.
- `nn.Sequential(Embeddings, position)` = do the embedding, then add position.
- **Xavier init:** starting weights are set to sensible random values (scaled by layer size) so training starts stably. `p.dim() > 1` = only for matrices, not for single vectors.

---

## `inference_test` (cells 53–54) — try it before training

```python
test_model = make_model(11, 11, 2)     # tiny: vocab 11, 2 layers
test_model.eval()                      # evaluation mode: dropout off
src = torch.tensor([[1,2,...,10]])
memory = test_model.encode(src, src_mask)
ys = torch.zeros(1, 1).type_as(src)    # start with token 0
for i in range(9):
    out = test_model.decode(memory, src_mask, ys, subsequent_mask(ys.size(1)).type_as(src.data))
    prob = test_model.generator(out[:, -1])      # only the last position
    _, next_word = torch.max(prob, dim=1)        # pick the most likely word
    ys = torch.cat([ys, torch.full((1,1), next_word, dtype=ys.dtype)], dim=1)
```
This is the **generation loop**:
1. Encode the source once → `memory`.
2. Start the output with one start token.
3. Repeat: feed the output so far to the decoder → take the prediction at the **last** position → append the most likely word → loop.

The output is **random garbage** because the model is untrained. This shows the plumbing works.

---

# Part 2: Training

Training = repeatedly showing examples and correcting mistakes. Cells 55–77 build the tools.

## `Batch` (cells 57–59) — packaging data and masks

```python
class Batch:
    def __init__(self, src, tgt=None, pad=2):
        self.src = src
        self.src_mask = (src != pad).unsqueeze(-2)
        if tgt is not None:
            self.tgt   = tgt[:, :-1]     # decoder input
            self.tgt_y = tgt[:, 1:]      # what the decoder should predict
            self.tgt_mask = self.make_std_mask(self.tgt, pad)
            self.ntokens = (self.tgt_y != pad).data.sum()
```
- **Padding:** sentences have different lengths, but a batch must be a neat rectangle, so short sentences are filled with a special `<blank>` ID (`pad`). The model should **ignore** these.
- `src_mask` = `True` where the word is real, `False` where it's padding.
- **Teacher forcing — the shift trick:** if the target is `<s> The cat sat </s>`:
  - `tgt` (input) = `<s> The cat sat` (drop the last)
  - `tgt_y` (answer) = `The cat sat </s>` (drop the first)
  
  At every position the model must predict the **next** word. One pass trains all positions simultaneously.
- `ntokens` = number of real (non-pad) target words, used to average the loss.
- `make_std_mask` combines "not padding" **and** `subsequent_mask` ("not future") using `&`.

## `TrainState` (cell 62)
A scoreboard: how many steps, accumulation steps, samples and tokens processed so far.

## `run_epoch` (cell 63) — one pass over the data
An **epoch** = one full pass through the training data. Core of the loop:

```python
for i, batch in enumerate(data_iter):
    out = model.forward(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)   # 1. predict
    loss, loss_node = loss_compute(out, batch.tgt_y, batch.ntokens)             # 2. measure error
    if mode is train:
        loss_node.backward()                  # 3. work out how to fix each weight (gradients)
        if i % accum_iter == 0:
            optimizer.step()                  # 4. update weights
            optimizer.zero_grad(set_to_none=True)   # 5. clear old gradients
        scheduler.step()                      # 6. adjust learning rate
```
- **Gradient accumulation (`accum_iter`):** add up gradients from several mini-batches before updating — like a bigger batch on a small GPU.
- Every 40 steps it prints progress: loss, tokens/second, learning rate.
- Returns the average loss per token and the updated `TrainState`.
- In `"eval"` mode no learning happens (`DummyOptimizer`, `DummyScheduler`).

*Like studying: attempt the question → check the answer key → note your errors → adjust your understanding → next question.*

Cells 64–65 describe the original paper's setup (4.5M sentence pairs, 8 GPUs, 12 hours for the base model).

## Optimizer and learning rate schedule (cells 66–70)

**Optimizer** = the rule for updating weights. They use **Adam**.

**Learning rate (lr)** = how big each correction step is. Too big = overshooting; too small = very slow.

The paper changes the lr during training:
```
lrate = d_model^(-0.5) · min( step^(-0.5), step · warmup^(-1.5) )
```
- **Warm-up** (first 4000 steps): lr rises linearly — early weights are random, so be gentle.
- **After warm-up:** lr slowly decreases with `1/√step` — small, careful adjustments later.

```python
def rate(step, model_size, factor, warmup):
    if step == 0: step = 1       # avoid 0 raised to a negative power
    return factor * (model_size ** (-0.5) * min(step ** (-0.5), step * warmup ** (-1.5)))
```
`LambdaLR` (a PyTorch scheduler) calls this function every step. `example_learning_schedule` plots three curves (up then down).

## Label smoothing (cells 71–77)

**Problem:** normally the correct word is labelled 100%, all others 0%. This trains the model to be *over-confident*.

**Fix:** soften the target, e.g. correct word = 90%, rest share the remaining 10%. Slightly lowers raw scores but improves real translation quality (BLEU).

```python
class LabelSmoothing(nn.Module):
    def __init__(self, size, padding_idx, smoothing=0.0):
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.confidence = 1.0 - smoothing
        ...
    def forward(self, x, target):
        true_dist = x.data.clone()
        true_dist.fill_(self.smoothing / (self.size - 2))                 # spread small mass
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)  # correct word gets confidence
        true_dist[:, self.padding_idx] = 0                                # never predict <blank>
        mask = torch.nonzero(target.data == self.padding_idx)
        if mask.dim() > 0:
            true_dist.index_fill_(0, mask.squeeze(), 0.0)                 # ignore padding rows
        return self.criterion(x, true_dist.clone().detach())
```
- `size - 2` because two entries (the correct word and the padding word) are excluded from sharing.
- `KLDivLoss` measures how different the model's predicted distribution `x` is from the smoothed target distribution.
- The cells after show a heat-map of target distributions and a plot proving that too-high confidence is penalised.

---

# A First Example: the Copy Task

Before real translation, test the whole system on something easy: **output the same numbers you were given.**

### `data_gen` (cell 80)
```python
data = torch.randint(1, V, size=(batch_size, 10))   # random numbers 1..V-1, 10 per row
data[:, 0] = 1                                      # first token = start symbol
src = data...clone();  tgt = data...clone()         # source and target are identical
yield Batch(src, tgt, 0)
```
`yield` makes this a **generator** — it hands out one batch at a time instead of building everything in memory.

### `SimpleLossCompute` (cell 82)
```python
def __call__(self, x, y, norm):
    x = self.generator(x)                                   # decoder output → log-probs
    sloss = self.criterion(x.view(-1, vocab), y.view(-1)) / norm
    return sloss.data * norm, sloss
```
Flattens `(batch, length)` into one long list of predictions, compares to the correct words, and divides by the number of tokens → loss per token. Returns the loss as a plain number (for logging) and as a graph node (for `.backward()`).

### `greedy_decode` (cells 83–85)
```python
memory = model.encode(src, src_mask)
ys = (start symbol)
for i in range(max_len - 1):
    out = model.decode(memory, src_mask, ys, subsequent_mask(...))
    prob = model.generator(out[:, -1])
    _, next_word = torch.max(prob, dim=1)       # pick the single most likely word
    ys = torch.cat([ys, next_word], dim=1)
return ys
```
**Greedy** = at each step choose the single best word, never reconsidering. Simple and fast, but not always optimal (beam search keeps several candidates).

### `example_simple_model` (cell 86) — putting training together
1. Vocabulary size 11, a small model (N=2).
2. Adam optimizer + warm-up schedule.
3. 20 epochs: train on 20 batches of 80, then evaluate on 5 batches.
4. Finally greedy-decode `[0,1,2,...,9]` — a trained model should print the same numbers back.

---

# Part 3: A Real Translation Example

Uses **Multi30k** — about 30,000 short image-caption sentences in German and English.

## Tokenisation and vocabulary (cells 89–91)

**Tokenisation** = splitting text into words: `"Ein Hund rennt."` → `["Ein", "Hund", "rennt", "."]`.
- `load_tokenizers` loads spaCy's German and English models (downloads them if missing).
- `tokenize(text, tokenizer)` returns the list of word strings.

**Vocabulary** = a dictionary mapping each word ↔ a unique ID.
- `stoi` = "string to index" (`"Hund" → 57`). `itos` = "index to string" (the reverse).
- Special tokens at fixed IDs: `<s>`=0 (start), `</s>`=1 (end), `<blank>`=2 (padding), `<unk>`=3 (unknown word).
- `Vocab` class: looking up a word not in the dictionary returns `default_idx` (3 = unknown).
- `build_vocabulary`: counts every word across train/validation/test (`Counter`), then assigns IDs from most common to least common.
- `load_vocab`: builds once and saves to `vocab.pt`; later runs just load the file (saves time).

## Making batches (cells 92–95)

### `collate_batch`
For each (German, English) pair:
1. tokenise → convert words to IDs,
2. wrap with start `<s>` and end `</s>` IDs,
3. **pad** with `<blank>` up to `max_padding` (e.g. 72) so all rows are equal length,
4. `torch.stack` into one tensor.

### `Multi30kDataset`
A `Dataset` is a PyTorch convention: needs `__len__` (how many examples) and `__getitem__` (give me example #i). It downloads Multi30k and returns `(german, english)` text pairs.

### `create_dataloaders`
A `DataLoader` automatically groups dataset items into batches (using `collate_fn`) and optionally shuffles. `DistributedSampler` splits the data between multiple GPUs so each handles a different part.

## Training the system (cells 96–98)

### `train_worker`
The full training recipe for one process/GPU:
1. Pick device (GPU if available, else CPU).
2. `make_model(...)` with N=6, move it to the device.
3. If multi-GPU: wrap in `DDP` (`DistributedDataParallel`) so GPUs share what they learn.
4. Create `LabelSmoothing` loss (smoothing 0.1), dataloaders, Adam optimizer, warm-up schedule.
5. For each epoch: **train** (`mode="train+log"`) → save a checkpoint file `multi30k_model_XX.pt` → **validate** (`mode="eval"`).
6. Save the final model `multi30k_model_final.pt`.

`state_dict()` = the model's learned weights; `torch.save` writes them to disk.

### `train_distributed_model` / `train_model`
If several GPUs exist, `mp.spawn` starts one process per GPU. Otherwise trains on one device (or CPU).

### `load_trained_model`
```python
config = {"batch_size": 32, "num_epochs": 8, "accum_iter": 10, "base_lr": 1.0,
          "max_padding": 72, "warmup": 3000, "file_prefix": "multi30k_model_", ...}
```
If `multi30k_model_final.pt` doesn't exist, train; then build the model and load the saved weights.

> Without a GPU, training 8 epochs on CPU can take very long.

---

# Extras and results

## Additional components (cells 100–108)
Features the notebook only *describes*:
1. **BPE / word-piece** – split rare words into sub-pieces (`Protokoll datei`) so the vocabulary stays small and unknown words are rarer.
2. **Shared embeddings** – reuse the same weights for source embedding, target embedding and generator (the code in cell 105 is under `if False:` so it never runs).
3. **Beam search** – keep the best *k* partial translations instead of only one (greedy). Better output; see OpenNMT-py.
4. **Model averaging** – average the weights of the last few checkpoints for a small accuracy boost (`average`, cell 108; it's illustrative — `m.params()` isn't a real PyTorch method).

## Results (cells 109–111)
The paper's big model scored **28.4 BLEU** on English→German and **41.0** on English→French (BLEU = a translation quality score), beating earlier models at lower training cost.

## `check_outputs` / `run_model_example` (cells 112–113)
Loads the trained model and, for a few validation sentences, prints:
- **Source Text (Input)** – German,
- **Target Text (Ground Truth)** – correct English,
- **Model Output** – what our model produced via `greedy_decode`.

---

# Attention Visualisation

Cells 114–122 draw **heat-maps** of the attention weights saved in `self.attn` earlier (that's why `MultiHeadedAttention` stores them).

- Rows = words asking, columns = words being looked at; brighter = more attention.
- `mtx2df` / `attn_map` – convert the weights to a chart table / draw one chart.
- `get_encoder`, `get_decoder_self`, `get_decoder_src` – fetch the stored weights from the three kinds of attention.
- `visualize_layer` – draws several heads for one layer.
- Three views: **Encoder self-attention**, **Decoder self-attention** (a triangle shape, because of the future mask), and **Decoder source attention** (which German words each English word looked at).

---

# The full picture in one diagram

```
            RAW TEXT: "Ein Hund rennt."
                   │  tokenize (spaCy)
                   ▼
            ["Ein","Hund","rennt","."]
                   │  Vocab: word → ID
                   ▼
            [4, 57, 91, 5] + <s>,</s>, padding
                   │  Embeddings (ID → 512 numbers) + PositionalEncoding
                   ▼
   ┌───────────── ENCODER (×6) ─────────────┐
   │  [ self-attention → feed-forward ]     │  each wrapped with residual + LayerNorm
   └─────────────────┬──────────────────────┘
                     │ memory
   ┌─────────────────▼── DECODER (×6) ──────────────────┐
   │ [ masked self-attn → cross-attn(memory) → FFN ]    │
   └─────────────────┬──────────────────────────────────┘
                     ▼
                 Generator → probabilities → pick word → append → repeat
                     ▼
            "A dog is running ."
```

**Training loop in one line:** `Batch` → model → `LabelSmoothing` loss → `backward()` → Adam `step()` with warm-up learning rate → repeat for many epochs.

---

## Cell-to-topic map

| Cells | Topic |
|---|---|
| 0–6 | Title, setup, imports, helpers |
| 7–12 | Background and architecture intro |
| 13–14 | `EncoderDecoder`, `Generator` |
| 17–25 | `clones`, `Encoder`, `LayerNorm`, `SublayerConnection`, `EncoderLayer` |
| 26–33 | `Decoder`, `DecoderLayer`, `subsequent_mask` |
| 34–41 | `attention`, `MultiHeadedAttention` |
| 42–50 | Feed-forward, embeddings, positional encoding |
| 51–54 | `make_model`, `inference_test` |
| 55–63 | `Batch`, `TrainState`, `run_epoch` |
| 64–70 | Data description, optimizer, learning rate schedule |
| 71–77 | Label smoothing |
| 78–86 | Copy task: `data_gen`, loss, `greedy_decode`, training |
| 87–91 | Real data, tokenisers, vocabulary |
| 92–95 | `collate_batch`, `Dataset`, dataloaders |
| 96–99 | `train_worker`, distributed training, loading model |
| 100–111 | BPE, shared embeddings, beam search, averaging, results |
| 112–113 | `check_outputs` |
| 114–122 | Attention visualisation |
| 123 | Conclusion |

---

## Glossary

| Term | Plain meaning |
|---|---|
| Token | A piece of text treated as one unit (usually a word) |
| Vocabulary | The dictionary of all known tokens and their IDs |
| Embedding | A word turned into a list of learnable numbers |
| Encoder | Reads the input and builds an understanding (memory) |
| Decoder | Writes the output using the memory and the words so far |
| Memory | The encoder's output |
| Attention | A weighted mix of values, where weights say "how relevant" |
| Self-attention | Words in the same sentence attend to each other |
| Cross-attention | Output words attend to input words |
| Query / Key / Value | Question / label / content in attention |
| Head | One of the 8 parallel attention "viewpoints" |
| Mask | A True/False grid blocking positions (padding or future) |
| Padding | Dummy tokens added to make all sentences equally long |
| Residual connection | Add the layer's input back to its output |
| LayerNorm | Rescale each word's numbers to a stable range |
| Dropout | Randomly switch off numbers during training to avoid memorising |
| Softmax | Turns scores into percentages that sum to 1 |
| Auto-regressive | Generate one token at a time using earlier ones |
| Teacher forcing | During training, feed the true previous words rather than the model's own guesses |
| Loss | A number measuring how wrong the model is |
| Gradient / backward | The direction to change each weight to reduce the loss |
| Optimizer (Adam) | The rule that updates the weights |
| Learning rate | Size of each weight update |
| Warm-up | Starting with a small learning rate and increasing it |
| Epoch | One full pass through the training data |
| Batch | A group of examples processed together |
| Label smoothing | Softening 100%/0% targets to reduce over-confidence |
| Greedy decoding | Always choose the single most likely next word |
| Beam search | Keep several best candidates while decoding |
| Checkpoint | A saved copy of the model's weights |
| BLEU | A score for translation quality (higher is better) |
| GPU | Graphics chip that does the maths much faster than a CPU |
