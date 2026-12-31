# How to Make a Domain-Specific Tokenizer

A **domain-specific tokenizer** is trained on text from one field (medicine, law, finance, code) so that the field's common terms are cut into fewer pieces.

New to the algorithm? Read [BPE_for_Beginners.md](BPE_for_Beginners.md) first.

## 1. Decide whether you need one

A custom tokenizer changes the token IDs. A pretrained model's embeddings only understand its original IDs, so **you cannot swap a new tokenizer into an existing model**.

| Your situation | What to do |
|---|---|
| Training a new model from scratch | Train a domain tokenizer (steps 2 to 7) |
| Fine-tuning a pretrained model | Keep its tokenizer and add a few domain tokens (step 8) |
| Building search or RAG on a hosted model | Use that model's tokenizer. You cannot change it |

## 2. Collect a domain corpus

The corpus decides what the tokenizer learns. This matters more than any setting.

- Use text that looks like what you will process later: same field, same style, same languages.
- Include the awkward parts: units, codes, IDs, abbreviations (`mg/dL`, `ICD-10-CM E11.65`).
- Remove duplicates, page headers and other boilerplate, or BPE will spend merges on them.
- Remove personal or confidential data. Frequent strings can end up readable in the vocabulary.
- Keep general text to a small share. Too much of it weakens the specialisation.

## 3. Split the data before training

| File | Used for |
|---|---|
| `domain_train.txt` | Training the tokenizer |
| `domain_heldout.txt` | Testing it. **Never** train on this |

Testing on training text makes any tokenizer look good. For both files, one document or paragraph per line is enough.

## 4. Choose the settings

**Algorithm.** Byte-level BPE is a good default: any text can be encoded, so nothing is "unknown". The other common choices are WordPiece (used by BERT) and Unigram (in SentencePiece).

**Vocabulary size.** Bigger means shorter sequences but a bigger model. A rough starting point:

| Training corpus | Vocabulary size |
|---|---|
| Under 1 billion tokens | 16k to 32k |
| 1 to 50 billion | 32k to 64k |
| 100 billion or more | 50k to 100k |

**Normalisation.** Be careful. Do not lowercase if case carries meaning (`mg` and `Mg` differ in medicine).

**Special tokens.** Decide them now (padding, start, end, and any chat or field markers), because adding them later changes the model's vocabulary.

## 5. Train

```bash
pip install tokenizers tiktoken
```

```python
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

tokenizer = Tokenizer(models.BPE())
tokenizer.normalizer = normalizers.NFC()  # consistent Unicode; no lowercasing
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=16_000,
    min_frequency=2,
    special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes
)
tokenizer.train(["domain_train.txt"], trainer)
tokenizer.save("domain_tokenizer.json")
print("vocabulary size:", tokenizer.get_vocab_size())
```

If the printed size is far below what you asked for, your corpus is too small to fill it.

## 6. Evaluate fairly

The main number is **fertility**: tokens divided by words. Lower is better.

```python
import tiktoken
from tokenizers import Tokenizer

custom = Tokenizer.from_file("domain_tokenizer.json")
general = tiktoken.get_encoding("o200k_base")

with open("domain_heldout.txt", encoding="utf-8") as f:
    texts = [line.strip() for line in f if line.strip()]

words = sum(len(t.split()) for t in texts)
encoders = {
    "custom": lambda t: custom.encode(t).ids,
    "o200k": general.encode,
}
for name, encode in encoders.items():
    tokens = sum(len(encode(t)) for t in texts)
    print(f"{name:8s} {tokens / words:.3f} tokens per word")

# Round trip: decoding must give back the original text
failures = [t for t in texts if custom.decode(custom.encode(t).ids) != t]
print("round-trip failures:", len(failures))
```

Check four things:

1. **Domain held-out text:** your tokenizer should beat the general one.
2. **General text:** it will probably do worse. That shows it specialised.
3. **Same-size control:** train a second tokenizer of the same vocabulary size on general text. If yours still wins, the gain comes from the domain data.
4. **Round trip:** there should be no failures (the NFC step can change unusual Unicode forms).

### Example: a medical tokenizer

These are the saved results in [04_custom_vs_general.ipynb](04_custom_vs_general.ipynb). The custom tokenizer has 16k tokens and was trained on PubMed abstracts. Each test used 2,000 held-out texts.

| Tokenizer | Medical fertility | General fertility |
|---|---|---|
| Custom medical (16k) | **1.381** | 1.575 |
| General BPE, same size (16k) | 1.759 | 1.207 |
| `cl100k` (about 100k) | 1.470 | 1.176 |
| `o200k` (about 200k) | 1.439 | **1.166** |

The medical tokenizer needs about 4% fewer tokens than `o200k` on medical text, with a far smaller vocabulary. On general text it needs about 35% more.

It does not win on every string. On `empagliflozin 10 mg daily` it used 10 tokens and `o200k` used 9. Judge by the held-out average, not by hand-picked examples.

## 7. Tune the vocabulary size

Train several sizes on the same data and stop where the gain becomes small. From the same notebook:

| Vocabulary | Average tokens per document | Change from previous |
|---|---|---|
| 16k | 186.3 | |
| 32k | 174.8 | -6.2% |
| 50k | 170.8 | -2.3% |
| 64k | 169.2 | -0.9% |
| 100k | 167.4 | -1.1% |

Most of the gain comes from 16k to 32k. After that you pay for many more embedding rows to save very few tokens.

## 8. Alternative: extend a pretrained tokenizer

If you are fine-tuning an existing model, add the important terms and resize its embeddings:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "Qwen/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name)

tokenizer.add_tokens(["empagliflozin", "acetylcholinesterase"])
model.resize_token_embeddings(len(tokenizer))
```

The new rows start out untrained, so fine-tune the model on text that contains these terms. Make sure the embedding rows are trainable: adapter methods such as LoRA often leave them frozen by default.

## Common mistakes

| Mistake | Result |
|---|---|
| Testing on training text | Results look better than they are |
| Swapping the tokenizer of a pretrained model | IDs point to the wrong embeddings and output is garbage |
| Comparing only against a much bigger or smaller vocabulary | You cannot tell whether the domain or the size caused the difference |
| Lowercasing by habit | Meaning is lost |
| Choosing the biggest vocabulary | Extra model size for little gain |
| Changing the tokenizer after model training starts | The model has to be retrained |

## Checklist

- [ ] I need a new tokenizer, not just a few added tokens
- [ ] Corpus is clean, representative and free of private data
- [ ] Held-out set is separate
- [ ] Trained with fixed special tokens
- [ ] Compared against a general tokenizer and a same-size control
- [ ] Round trip passes
- [ ] Vocabulary size chosen from a sweep
- [ ] `domain_tokenizer.json` is versioned with the model that uses it
