# Understanding tokenizer.py

[tokenizer.py](tokenizer.py) converts a Python string into a list of integer IDs and converts IDs back into text. It also contains the algorithm for learning the conversion rules. [Understanding train_tokenizer.py](understanding_train_tokenizer.md) explains how the training script supplies text, checks the result and saves it.

The most useful distinction is **when the pair is chosen**. During training, the most frequent remaining pair wins. During encoding, the earliest learned rule that still applies wins. Encoding a new prompt never changes the vocabulary.

## 1. Follow a Finnish sentence through the tokenizer

Run this from `~/sandbox` with the virtual environment active.

```bash
python -m llm.tokenization.tokenizer "Koira juoksee metsässä."
```

With the project's [finnish_bpe.json](finnish_bpe.json), the output is

```text
23 characters -> 8 tokens
   75  'K'
  308  'oi'
  423  'ra'
 5021  ' juoks'
  446  'ee'
 4138  ' metsä'
 1128  'ssä'
   46  '.'
Decoded: Koira juoksee metsässä.
```

The tokenizer first finds four text pieces. It then encodes each piece independently.

| Piece matched by `PIECE` | Token strings | Token IDs |
|---|---|---|
| `'Koira'` | `'K'`, `'oi'`, `'ra'` | `75, 308, 423` |
| `' juoksee'` | `' juoks'`, `'ee'` | `5021, 446` |
| `' metsässä'` | `' metsä'`, `'ssä'` | `4138, 1128` |
| `'.'` | `'.'` | `46` |

The leading spaces in the second and third pieces belong to the tokens. When the language model receives ID 4138, its embedding layer looks up row 4138 of the embedding matrix. The tokenizer determines which row to use. Training the language model determines the numbers in that row.

## 2. How text becomes pieces and bytes

The regular expression near the top of the file decides where merging is allowed.

```python
PIECE = re.compile(r" ?[^\W\d_]+| ?\d{1,3}| ?[^\w\s]+|.", re.DOTALL)
```

Read the alternatives separated by `|` from left to right. In the first three, ` ?` means zero or one literal space.

| Pattern | What it consumes |
|---|---|
| ` ?[^\W\d_]+` | A run of word characters excluding decimal digits and underscore, including Finnish letters |
| ` ?\d{1,3}` | One to three decimal digits |
| ` ?[^\w\s]+` | A run of symbols or punctuation outside word characters and whitespace |
| `.` | One remaining character, including a newline because of `re.DOTALL` |

`PIECE.finditer(text)` yields match objects in order. `match[0]` extracts the entire matched string. For example, two spaces before a number leave the first space on its own.

```python
from llm.tokenization.tokenizer import PIECE

text = "Koira juoksee metsässä.  12345\n"
print([match[0] for match in PIECE.finditer(text)])
# ['Koira', ' juoksee', ' metsässä', '.', ' ', ' 123', '45', '\n']
```

Each piece becomes UTF-8 bytes. Python exposes a byte as an integer from 0 to 255. This gives the tokenizer a way to represent any valid UTF-8 string before learning a single merge.

```python
print(list("ä".encode("utf-8")))  # [195, 164]
print(list("a".encode("utf-8")))  # [97]
```

## 3. How the vocabulary is built

`Tokenizer.__init__` constructs two lookup tables. `self.vocab[id]` gives the bytes for a token. `self.ranks[(left, right)]` gives the ID created by a merge. Because IDs increase with each merge, that ID also tells us the rule's priority.

| ID | Meaning | Bytes contributed when decoding |
|---:|---|---|
| 0–255 | One byte per ID | The corresponding byte |
| 256 | PAD, reserved for padding | Empty |
| 257 | BOS, beginning of sequence | Empty |
| 258 | EOS, end of sequence | Empty |
| 259–8191 | Learned merges in the bundled vocabulary | Concatenated bytes of the two inputs |

`BASE_SIZE` equals `256 + len(SPECIAL)`, or 259. Calling `Tokenizer()` gives just these base entries. Calling `Tokenizer.load(DEFAULT_TOKENIZER)` adds the 7,933 learned merges.

Here are the first three rules in the bundled Finnish vocabulary.

| Input pair | New ID | Decoded bytes |
|---|---:|---|
| `(195, 164)` | 259 | `ä` |
| `(116, 97)` | 260 | `ta` |
| `(105, 110)` | 261 | `in` |

The constructor processes one rule at a time.

```python
self.ranks[left, right] = len(self.vocab)
self.vocab.append(self.vocab[left] + self.vocab[right])
```

For the first rule the list has length 259. Appending creates index 259, which matches the ID just recorded. A later rule can use that index to build a longer sequence. The constructor rejects non-integer IDs, negative or forward references, references to special IDs and duplicate pairs.

## 4. How learn_merges finds the next pair

To see every step, use the toy training data from the [training guide](understanding_train_tokenizer.md). The training portion contains nine copies of `"kala\n"`. Its vocabulary is deliberately different from the project's Finnish vocabulary.

```python
from llm.tokenization.tokenizer import Tokenizer

toy = Tokenizer.train("kala\n" * 9, vocab_size=262)
print(toy.ranks)                   # {(97, 108): 259, (107, 259): 260, (260, 97): 261}
print(toy.encode("kala\n"))        # [261, 10]
print(repr(toy.decode([261, 10]))) # 'kala\n'
```

### Count adjacent pairs

`count_pairs` uses `Counter(zip(ids, ids[1:]))`. The slice `ids[1:]` drops the first ID. Zipping the two sequences pairs each ID with its immediate neighbor.

```text
"kala"       k    a    l    a
ids        107   97  108   97
ids[1:]     97  108   97
pairs      (107,97)  (97,108)  (108,97)
```

The newline forms a separate piece, so there is no pair joining the final `a` to the newline.

### Choose a winner and replace it

Each pair occurs once per line, giving each a count of nine. The code breaks ties using the smaller pair of integer IDs. Python compares the first numbers first and then the second numbers if needed. That makes `(97, 108)` the first winner.

| Step | Current representation of `kala` | Winning pair | Result |
|---|---|---|---|
| 1 | `[107, 97, 108, 97]` | `(97, 108)` → 259 | `[107, 259, 97]` |
| 2 | `[107, 259, 97]` | `(107, 259)` → 260 | `[260, 97]` |
| 3 | `[260, 97]` | `(260, 97)` → 261 | `[261]` |

`merge_pair` walks left to right. On a match it appends the new ID and advances by two. Otherwise it copies one ID and advances by one. Counting can include overlapping pairs, but replacing one consumes both positions.

```python
from llm.tokenization.tokenizer import count_pairs, merge_pair

print(count_pairs([97, 97, 97]))                # Counter({(97, 97): 2})
print(merge_pair([97, 97, 97], (97, 97), 259))  # [259, 97]
```

### Update only the affected pieces

Recounting an entire corpus after every merge would repeat a lot of work. The implementation keeps the following structures synchronized.

| Variable | Purpose | Example before the first merge |
|---|---|---|
| `frequencies` | Count identical pieces once, then discard this temporary table | `"kala"` occurs 9 times |
| `pieces[i]` | Current representation of one distinct piece | `b"kala"` initially, then a list of IDs |
| `weights[i]` | How many times this piece occurs | 9 |
| `counts[pair]` | Total weighted occurrences in the corpus | `counts[(97, 108)] == 9` |
| `locations[pair]` | Set of piece indices containing the pair | `{0}` for `al` |
| `heap` | Candidate pairs ordered by negative count and then pair IDs | `(-9, (97, 108))` wins |

A Python min-heap returns the smallest entry. Negating the count puts the most frequent pair first. Only pairs occurring at least twice are candidates. When the heap runs out of valid entries before reaching the target, the `else` attached to `while heap` raises a `ValueError`.

After selecting a winner, the loop uses `list(locations[winner])` to take a snapshot because it updates the same index while iterating. It counts pairs in each affected piece before and after the replacement.

```python
for pair in before.keys() | after.keys():
    delta = after[pair] - before[pair]
    counts[pair] += delta * weights[i]
```

This excerpt shows the arithmetic. The union `|` includes pairs that disappeared and pairs that just appeared. A missing `Counter` entry returns zero. When `al` becomes 259, the pair `(107, 97)` disappears from `kala`. Its contribution changes by `(0 - 1) × 9 = -9`. The new pair `(107, 259)` gains nine occurrences.

Updated candidates are pushed onto the heap. Older entries can remain there. When popping an entry, `counts[winner] == -negative_count` checks that its stored count is still current. Stale entries are skipped.

## 5. How encode applies the learned rules

`encode_piece` starts again with raw byte IDs. On each pass it runs

```python
pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, len(self.vocab)))
```

1. `zip` produces the adjacent pairs currently present.
2. `lambda p: ...` assigns each candidate a sorting value. A known pair gets its learned ID. An unknown pair gets `len(self.vocab)`, larger than every valid ID.
3. `min` returns the pair with the lowest sorting value, keeping the pair itself available for replacement.
4. If that pair is unknown, all remaining pairs are unknown, so the loop stops. Otherwise `merge_pair` replaces it and the loop considers the new neighbors.

For example, the toy rule for `kal` can only apply after `al` has become 259. Running the rules in the right order is what lets three short rules produce one token for `kala`.

`encode` runs this process for each regex piece. It wraps `encode_piece` with `lru_cache(maxsize=65_536)` so repeated pieces in one call can reuse their lists of IDs. `ids.extend(...)` copies those IDs into a single flat list. The cache is local to that call.

### Special tokens

```python
from llm.tokenization.tokenizer import DEFAULT_TOKENIZER, Tokenizer

tok = Tokenizer.load(DEFAULT_TOKENIZER)
print(tok.encode("ä"))                        # [259]
print(tok.encode("ä", bos=True, eos=True))    # [257, 259, 258]
print(tok.decode([257, 259, 258]))            # ä
```

The `*` in `encode(self, text, *, bos=False, eos=False)` makes the flags keyword-only. Both default to false. Typing the literal characters `"<EOS>"` encodes ordinary text. The special ID 258 is inserted with `eos=True`.

Our [corpus encoder](../preprocessing/encode_corpus.py) calls `encode_piece` directly and adds no EOS markers. A model trained on those files has no examples of where to predict EOS. Enabling EOS during sampling alone cannot teach that behavior.

## 6. How decode recovers the string

`decode` checks each ID, looks up its bytes and extends a `bytearray`. It decodes the combined byte sequence once, at the end. Consider a tokenizer with no learned merges.

```python
from llm.tokenization.tokenizer import Tokenizer

raw = Tokenizer()
print(raw.encode("ä"))                     # [195, 164]
print(raw.decode([195, 164]))              # ä
print(raw.decode([195], errors="replace")) # �
```

Byte 195 starts a two-byte UTF-8 character. Decoding it alone with the default `errors="strict"` would raise `UnicodeDecodeError`. Generation uses `errors="replace"` so an incomplete generated character can be displayed. An ID outside the vocabulary still raises `ValueError`.

## 7. Saving, loading and testing

`to_dict()` stores a format identifier, the names of the special tokens in order and the list of merge pairs. `list(self.ranks)` returns dictionary keys in insertion order. That order is enough to reconstruct every learned ID, starting at 259.

`save` uses file mode `"x"` to create a new JSON file exclusively. `load` checks the format and special-token order, then calls the constructor to rebuild both tables. As a result, reordering the merges can change token IDs or make references invalid.

The inspection command at the top loads this JSON, displays each token using `!r` so spaces and escapes remain visible, then decodes the full sequence. To check the algorithm against a simpler implementation, run

```bash
python -m unittest tests.test_tokenizer -v
```

[The tests](../../tests/test_tokenizer.py) include `simple_bpe`, which recounts every pair after each merge. Comparing its merge list with the optimized version checks that the indexing and heap shortcuts preserve the same decisions.
