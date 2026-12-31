# Attention Mechanism in `AnnotatedTransformer.ipynb`

The notebook implements the Transformer from [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). Attention lets each token build its representation by taking a weighted mix of other tokens, with the weights learned from data.

## Flow

```
tokens → embedding + positional encoding
       → Encoder × N:  self-attention → feed-forward            → memory
       → Decoder × N:  masked self-attention → cross-attention (memory) → feed-forward
       → Generator → next-token probabilities
```

## How information flows toward the goal

The goal is to predict the next target word correctly. The example below translates *"Der Hund läuft"* into *"The dog runs"*; what each stage is said to learn is illustrative.

| Step | What goes in → what comes out | Value added |
|---|---|---|
| 1. Embedding | Word IDs → one 512-number vector per word | Turns a symbol into something the model can compute with |
| 2. Positional encoding | Vectors → vectors + position | *"Hund"* now carries that it is the second word |
| 3. Encoder self-attention | Each source word reads all source words | Adds context: *"läuft"* can pick up that *"Hund"* is the one running |
| 4. Encoder feed-forward | Each position processed alone | Refines what was just gathered |
| 5. Repeat steps 3–4, six times | Output is `memory` | Each layer builds on the one before, giving richer representations |
| 6. Decoder masked self-attention | Words generated so far read each other | Knows what has already been said (*"The dog"*) |
| 7. Decoder cross-attention | Decoder query reads `memory` | Fetches the source information needed now (*"läuft"*) |
| 8. Decoder feed-forward, six layers in all | Steps 6–8 repeat | Sharpens the representation of what comes next |
| 9. Generator | Final vector → a score for every vocabulary word | Turns meaning into a choice: *"runs"* |

The chosen word is appended to the decoder input, and steps 6–9 repeat until the end token. The encoder runs only once per sentence.

## How the value gets built

### Inside one attention step

Each word is projected into a query, a key and a value. Suppose one query scores three words as `[2, 1, 0]` (already scaled by `√d_k`). The numbers are made up and use 2 dimensions instead of 64.

| Word | Score | Weight after softmax | Value vector | Weight × value |
|---|---|---|---|---|
| A | 2 | 0.665 | `[1, 0]` | `[0.665, 0.000]` |
| B | 1 | 0.245 | `[0, 1]` | `[0.000, 0.245]` |
| C | 0 | 0.090 | `[1, 1]` | `[0.090, 0.090]` |
| **Sum** | | **1.000** | | **`[0.755, 0.335]`** |

The sum is mostly A's content, with a little from B and C. With 8 heads, this happens 8 times in parallel, and the results are concatenated and passed through a final linear layer.

### Across layers

Each sublayer **adds** to the vector instead of replacing it. This is the residual connection in `SublayerConnection`:

```
x = x + dropout(sublayer(norm(x)))
```

If a word's vector is `[0.2, 0.5]` and attention contributes `[0.755, 0.335]`, the new vector is `[0.955, 0.835]` (ignoring dropout). The original information stays, and context is layered on top. The same happens after the feed-forward sublayer, through all six layers.

### Over training

At first all the weights are random, so attention mixes words meaninglessly. Training repeats this loop:

```
predict next word → compare with the correct word (loss) → backpropagate → update weights
```

The updates change the projections for Q, K and V, so queries gradually match the keys that help prediction, and values carry more useful content. Nobody tells the model which words to attend to; it learns this from reducing the loss.

## Core attention methods

| Method | What it does | Why it is used |
|---|---|---|
| `attention()` | Computes `softmax(QKᵀ / √d_k) V` | **Query** is what a token is looking for, **key** is what each token is matched on, **value** is the content passed on |
| `/ √d_k` | Scales the scores | Large dot products would saturate the softmax and leave very small gradients |
| `masked_fill(mask == 0, -1e9)` | Blocks chosen positions | They get almost zero weight after softmax |
| `MultiHeadedAttention` | Splits 512 dimensions into 8 heads of 64, attends in parallel, then concatenates | Each head can learn a different kind of relationship |
| Four `nn.Linear` layers | Three project Q, K and V; one combines the head outputs | These are the learned weights; `attention()` itself has none |
| `self.attn` | Stores the last attention weights | Used later for the plots |

## The three uses of attention

| Where | Call | Purpose |
|---|---|---|
| Encoder self-attention | `self_attn(x, x, x, mask)` | Each source word sees the whole source sentence |
| Decoder self-attention | `self_attn(x, x, x, tgt_mask)` | Each target word sees only itself and earlier words |
| Decoder cross-attention | `src_attn(x, m, m, src_mask)` | The word being generated looks at the relevant source words (`m` is the encoder output) |

## Masking

| Method | Why it is used |
|---|---|
| `subsequent_mask()` | Stops the decoder from seeing future words, which would let it copy the answer during training |
| `Batch.src_mask` | Ignores padding in the source |
| `Batch.make_std_mask()` | Combines the padding and future-word masks for the target |

## Supporting parts

| Component | Why it is needed |
|---|---|
| `PositionalEncoding` | Attention has no sense of word order, so position is added with sine and cosine waves |
| `SublayerConnection` | Residual connection, layer norm and dropout keep deep stacks trainable. It normalizes *before* the sublayer, a simplification of the paper's order |
| `PositionwiseFeedForward` | Processes each position independently after attention has mixed information between positions |
| `EncoderLayer`, `DecoderLayer` | Wire the pieces above into one repeatable block |
| `make_model()` | Builds the full model (defaults: N=6, 512 dimensions, 8 heads) with Xavier initialization |

## What the notebook demonstrates

| Demo | What it shows |
|---|---|
| `example_mask` | A plot of which positions the decoder may see |
| `example_positional` | The sine and cosine patterns |
| `inference_test` | The untrained model runs end to end but predicts meaningless output |
| `example_simple_model` | A small model is trained to copy a number sequence, a check that attention and training work |
| `greedy_decode` | Generates one token at a time, always picking the most likely one |
| `run_model_example` | German to English translation on Multi30k, using a saved model (`multi30k_model_final.pt`) |
| `visualize_layer` | Heatmaps for heads 0, 2, 4 and 6, showing which words attend to which in all three attention types |

## Encoder-decoder vs. decoder-only

The notebook builds an **encoder-decoder** model. **Decoder-only** models, such as GPT and Llama, drop the encoder and treat the input and output as one sequence. The notebook does not implement one.

```
Encoder-decoder:  source → Encoder → memory
                                        ↓ cross-attention
                  target so far → Decoder → next word

Decoder-only:     prompt + output so far → Decoder → next word
```

| Aspect | Encoder-decoder (this notebook) | Decoder-only |
|---|---|---|
| Stacks | Two: encoder and decoder | One |
| Input | Source and target kept separate | One continuous sequence |
| Attention types | Three: encoder self, decoder masked self, cross | One: masked self-attention |
| Sublayers per decoder layer | Three | Two: masked self-attention and feed-forward |
| How the source is read | In both directions: every source word sees all the others | Left to right: a word sees only itself and earlier words |
| How output gets source information | Cross-attention to `memory` | Self-attention back to the prompt tokens |
| Training target | Predict the target sentence, given the source | Predict the next token at every position |
| Typical use | Translation, summarization | General text generation, chat |

### The same example in both

Translating *"Der Hund läuft"*:

- **Encoder-decoder:** the encoder reads all three German words together, so the vector for *"Hund"* can use *"läuft"*. The decoder then produces *"The dog runs"*, looking back at `memory` for each word.
- **Decoder-only:** the model receives something like `Translate to English: Der Hund läuft →` and continues it. The vector for *"Hund"* cannot use *"läuft"*, which comes later. Later positions, including the ones generating the output, can still attend to both.

### What would change in the code

| Component | Change |
|---|---|
| `Encoder`, `EncoderLayer` | Removed |
| `DecoderLayer` | Remove `src_attn` and its `SublayerConnection` |
| `EncoderDecoder` | Replaced by embedding → decoder → generator |
| `src_mask` | No longer separate; padding and `subsequent_mask()` apply to the single sequence |
| `attention()`, `MultiHeadedAttention` | Unchanged |

The attention calculation is the same in both. What differs is which tokens each query is allowed to see, and where the keys and values come from.

## The key idea

Recurrent networks process a sentence one word at a time. Attention connects any two words directly and computes all positions in parallel during training. Generation is still one token at a time.
