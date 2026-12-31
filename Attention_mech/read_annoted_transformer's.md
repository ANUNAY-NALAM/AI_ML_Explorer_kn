# Reading the Annotated Transformer (notebook walkthrough, cells 0–14)

This file explains `Annoted_transformers.ipynb` up to `subsequent_mask`. It is based on "Attention Is All You Need" (Vaswani et al., 2017). So far the notebook has built the **skeleton** of the Transformer. Attention, feed-forward, embeddings and positional encoding are *not defined yet* — the classes below take them as constructor arguments.

---

## 1. Setup (cells 0–2)

**Cell 0 – installs.** `GPUtil` (GPU monitoring) and two spaCy tokenizer models: `de_core_news_sm` (German) and `en_core_web_sm` (English). The task is German→English translation.

**Cell 1 – imports.** Main groups:
- `torch`, `torch.nn`, `log_softmax`, `pad` – model building.
- `math`, `copy`, `time` – utilities (`copy.deepcopy` is used to clone layers).
- `LambdaLR` – learning-rate schedule (the paper's warm-up schedule, later).
- `DataLoader`, `Dataset`, `spacy`, `datasets.load_dataset`, `Counter` – data and vocabulary.
- `DistributedSampler`, `DDP`, `torch.multiprocessing` – multi-GPU training later.
- `altair`, `pandas` – visualisations.
- `RUN_EXAMPLES = True` – flag to switch off the demo cells.

**Cell 2 – helpers.**
- `show_example` / `execute_example`: run a function only if the file is run as a notebook (`__name__ == "__main__"`) and `RUN_EXAMPLES` is True.
- `DummyOptimizer` / `DummyScheduler`: do-nothing stand-ins, used when evaluating without training.

---

## 2. Background text (cells 3–4)

- **Cell 3** (markdown): why self-attention. Convolutional models (ConvS2S, ByteNet) need a number of operations that grows with the distance between two positions (linear / logarithmic). The Transformer relates any two positions in a **constant** number of operations. The cost is blurred resolution from averaging, which **Multi-Head Attention** compensates for.
- **Cell 4** (markdown): the encoder–decoder idea.
  - Encoder: input symbols `(x1..xn)` → continuous representations `z = (z1..zn)`.
  - Decoder: from `z`, generates outputs `(y1..ym)` **one at a time**, feeding earlier outputs back in (**auto-regressive**).

---

## 3. Model skeleton (cells 5–14)

### `EncoderDecoder` (cell 5) — the top-level model
Holds five parts: `encoder`, `decoder`, `src_embed`, `tgt_embed`, `generator`.

```
forward(src, tgt, src_mask, tgt_mask)
    = decode( encode(src, src_mask), src_mask, tgt, tgt_mask )
encode : src -> src_embed -> encoder          (returns "memory")
decode : tgt -> tgt_embed -> decoder(memory)
```
- `src_mask` hides padding in the source.
- `tgt_mask` hides padding **and** future tokens in the target.

### `Generator` (cell 6) — the output head
`Linear(d_model → vocab)` followed by `log_softmax`. Converts each decoder vector into log-probabilities over the target vocabulary. (Log-probs pair with a KL/NLL loss later.)

### `clones` (cell 7)
`nn.ModuleList` of `N` **deep copies** of a module. Each copy has its own independent weights — this is how "N = 6 identical layers" is built.

### `Encoder` (cell 8)
A stack of `N` encoder layers, then a final `LayerNorm`. The forward pass just loops: `x = layer(x, mask)`.

### `LayerNorm` (cell 9)
Normalises over the **last dimension** (the feature dimension) for each token:

```
out = a_2 * (x - mean) / (std + eps) + b_2
```
`a_2` (scale, init 1) and `b_2` (shift, init 0) are learnable. `eps` avoids division by zero. Unlike BatchNorm it does not depend on the batch.

### `SublayerConnection` (cell 10) — residual + norm + dropout
```
x + dropout( sublayer( norm(x) ) )
```
- Wraps *any* sublayer (attention or feed-forward) with a **residual connection**.
- The paper does `LayerNorm(x + sublayer(x))` (norm last). This code puts the norm **first** (pre-norm) for simplicity — it is a known, common variant. This is why `Encoder`/`Decoder` add one extra `LayerNorm` at the very end.
- Residual connections need input and output sizes to match, hence all layers use `d_model`.

### `EncoderLayer` (cell 11)
Two sublayers, each wrapped in a `SublayerConnection`:
1. **Self-attention**: `self_attn(x, x, x, mask)` — query, key and value all come from the same sequence.
2. **Feed-forward** network.

The `lambda` is needed because `SublayerConnection` calls `sublayer(norm(x))` with one argument, but attention needs `(q, k, v, mask)`.

### `Decoder` (cell 12)
Same pattern as `Encoder`: `N` layers, then `LayerNorm`. Each layer also receives `memory` (the encoder output) and both masks.

### `DecoderLayer` (cell 13)
Three sublayers:
1. **Masked self-attention** over the target so far — `self_attn(x, x, x, tgt_mask)`.
2. **Source (cross) attention** — `src_attn(x, m, m, src_mask)`: queries come from the decoder, keys/values from the encoder `memory`. This is where the decoder "looks at" the source sentence.
3. **Feed-forward**.

### `subsequent_mask` (cell 14) — the "no peeking" mask
```python
attn_shape = (1, size, size)
mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(torch.bool)
return mask == 0
```
- `triu(..., diagonal=1)` keeps the strictly upper triangle (the **future** positions) as `1`.
- `== 0` flips it: `True` where attention is **allowed** (current and past tokens), `False` for future ones.

For `size = 4` the result (row = query position, column = key position) is:

```
T F F F
T T F F
T T T F
T T T T
```
Position 2 can see positions 0, 1, 2 but not 3. This preserves the auto-regressive property: predicting token *i* depends only on tokens < *i*.

---

## 4. Data flow so far

```
src tokens ─► src_embed ─► Encoder (N × [self-attn → FFN]) ─► memory
                                                                │
tgt tokens ─► tgt_embed ─► Decoder (N × [masked self-attn → cross-attn(memory) → FFN])
                                                                │
                                                          Generator ─► log-probs over vocab
```

## 5. Still to come (referenced but undefined)
`self_attn` / `src_attn` (**MultiHeadedAttention** and scaled dot-product `attention`), `feed_forward` (**PositionwiseFeedForward**), `src_embed` / `tgt_embed` (**Embeddings** + **PositionalEncoding**), and a `make_model` function to assemble everything. Running `EncoderDecoder` or `EncoderLayer` before those exist will fail.
