# Byte Pair Encoding (BPE) for Beginners

## 1. The problem: computers only understand numbers

A language model cannot read text. Text must first be cut into pieces, and each piece gets a number (an **ID**).

```
"lowest"  ->  ["low", "est"]  ->  [57, 112]      (IDs are made up)
```

- Each piece is called a **token**.
- The program that does the cutting is called a **tokenizer**.
- The list of all pieces it knows is called the **vocabulary**.

The question is: **how big should the pieces be?**

| Piece size | Example for "lowest" | Problem |
|---|---|---|
| Whole words | `lowest` | You need a huge list, and any new word is unknown |
| Single letters | `l` `o` `w` `e` `s` `t` | The list is tiny, but every sentence becomes very long |
| **Subwords (BPE)** | `low` `est` | A good middle ground |

## 2. The big idea

> Start with single letters. Find the two neighbours that appear together most often. Glue them into one piece. Repeat.

It is like texting shortcuts: if you type the same letters together all the time, you give them one shortcut.

BPE knows no grammar. It only **counts**.

## 3. A worked example

Suppose our training text contains these words:

| Word | Times seen |
|---|---|
| low | 5 |
| lower | 2 |
| newest | 6 |
| widest | 3 |

### Step 0: split every word into letters

We add `</w>` to mean "the word ends here". This lets the tokenizer tell an `est` at the end of a word (new**est**) from one at the start (**est**ate).

```
l o w </w>           (5 times)
l o w e r </w>       (2 times)
n e w e s t </w>     (6 times)
w i d e s t </w>     (3 times)
```

### Step 1: count neighbouring pairs

A pair is two pieces sitting side by side. If a word appears 6 times, each of its pairs counts 6 times.

Some of the counts:

| Pair | Found in | Count |
|---|---|---|
| `e` `s` | newest (6) + widest (3) | **9** |
| `s` `t` | newest (6) + widest (3) | 9 |
| `w` `e` | lower (2) + newest (6) | 8 |
| `l` `o` | low (5) + lower (2) | 7 |
| `n` `e` | newest (6) | 6 |

### Step 2: merge the most common pair

`e` + `s` becomes the new piece `es`. (It ties with `s t` at 9, so we just take the first one.)

```
n e w es t </w>
w i d es t </w>
```

### Step 3: repeat

Count again, merge again. Here are the first 8 merges:

| # | Merge | New piece | Count |
|---|---|---|---|
| 1 | `e` + `s` | `es` | 9 |
| 2 | `es` + `t` | `est` | 9 |
| 3 | `est` + `</w>` | `est</w>` | 9 |
| 4 | `l` + `o` | `lo` | 7 |
| 5 | `lo` + `w` | `low` | 7 |
| 6 | `n` + `e` | `ne` | 6 |
| 7 | `ne` + `w` | `new` | 6 |
| 8 | `new` + `est</w>` | `newest</w>` | 6 |

Look at what happened: BPE discovered `est`, a real English ending, just by counting.

**This ordered list of merges is the trained tokenizer.**

## 4. Using it on new words

To split a new word, break it into letters and apply the same merges **in the same order**.

`lowest` was never in the training text:

```
start:          l o w e s t </w>
merge 1 (es):   l o w es t </w>
merge 2 (est):  l o w est </w>
merge 3:        l o w est</w>
merge 4 (lo):   lo w est</w>
merge 5 (low):  low est</w>
```

Result: `["low", "est</w>"]`. A brand-new word, built from known pieces.

`newer` becomes `["new", "e", "r", "</w>"]`. The part it knows (`new`) stays together, and the rest falls back to letters.

## 5. Try it in Python

No libraries needed. Copy this into a file and run it.

```python
from collections import Counter

corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}


def merge(symbols, pair):
    """Glue every occurrence of `pair` into one piece."""
    result, i = [], 0
    while i < len(symbols):
        if tuple(symbols[i:i + 2]) == pair:
            result.append(pair[0] + pair[1])
            i += 2
        else:
            result.append(symbols[i])
            i += 1
    return result


# Training
words = {w: list(w) + ["</w>"] for w in corpus}
merges = []

for _ in range(8):
    pairs = Counter()
    for word, symbols in words.items():
        for pair in zip(symbols, symbols[1:]):
            pairs[pair] += corpus[word]

    best = max(pairs, key=pairs.get)
    merges.append(best)
    words = {w: merge(s, best) for w, s in words.items()}


# Using the tokenizer
def tokenize(word):
    symbols = list(word) + ["</w>"]
    for pair in merges:
        symbols = merge(symbols, pair)
    return symbols


print(tokenize("lowest"))  # ['low', 'est</w>']
print(tokenize("newer"))   # ['new', 'e', 'r', '</w>']
```

## 6. Why "Byte" Pair Encoding?

Computers store text as **bytes**: numbers from 0 to 255.

```python
list("Hi".encode("utf-8"))    # [72, 105]
list("👋".encode("utf-8"))    # [240, 159, 145, 139]
```

Our example started from letters. Tokenizers such as the GPT ones start from these **256 bytes** instead. That way any text (emoji, Bengali, code) can always be represented, and nothing is ever "unknown".

The merging idea is exactly the same. Real tokenizers just train on far more text and learn many thousands of merges.

## 7. Common beginner questions

**Is a token the same as a word?**
No. A token can be a whole word, part of a word, a single character or even a single byte.

**Does the tokenizer understand meaning?**
No. It only knows what appeared together often. Splits can look odd: OpenAI's `cl100k_base` cuts "unhappiness" into `un` `h` `appiness`.

**Who decides how many merges to do?**
You do. More merges mean a bigger vocabulary and shorter token sequences.

**Why do some languages need more tokens?**
If a language was rare in the training text, its pieces were merged less often, so its words stay split into smaller parts.

## 8. Summary

1. Split words into small pieces (letters or bytes).
2. Count neighbouring pairs.
3. Merge the most common pair.
4. Repeat.
5. To tokenize new text, replay the merges in order.

**Next step:** open [BPE_Explained.ipynb](BPE_Explained.ipynb) and run the code yourself.
