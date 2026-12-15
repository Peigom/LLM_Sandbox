# Understanding train_tokenizer.py

[train_tokenizer.py](train_tokenizer.py) turns a UTF-8 text file into a reusable vocabulary. In this project, *training a tokenizer* means counting adjacent byte sequences and learning which ones to combine. It runs on the CPU using the Python standard library. The language model learns its embedding weights separately.

The script handles file paths, the training split, timing and verification. [tokenizer.py](tokenizer.py) implements the byte-pair encoding (BPE) algorithm. To follow the implementation inside `learn_merges()`, see [Understanding tokenizer.py](understanding_tokenizer.md#4-how-learn_merges-finds-the-next-pair).

## Try a complete run in miniature

Run the following from `~/sandbox` with the virtual environment active. It creates a temporary directory, runs the actual training script and prints the resulting vocabulary. Python cleans up the temporary files when the example finishes.

```bash
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

with TemporaryDirectory() as folder:
    text = Path(folder) / "toy.txt"
    output = Path(folder) / "toy.json"
    text.write_text("kala\n" * 10, encoding="utf-8")
    subprocess.run([
        sys.executable, "-m", "llm.tokenization.train_tokenizer",
        "--text", str(text),
        "--vocab-size", "262",
        "--output", str(output),
    ], check=True)
    print(output.read_text(encoding="utf-8"))
PY
```

`sys.executable` selects the same Python interpreter that is running the example. `check=True` makes a failed training command raise an exception.

Look for these lines among the output.

```text
Training characters: 45. Held out: 5.
262 tokens, latest pair count 9
Held out: 2 tokens, 2.50 characters/token
```

Why 262 tokens for such a short text? The tokenizer starts with 256 byte IDs and 3 special IDs. A target of 262 leaves room for exactly **three learned merges**. Here is the full merge list from this run.

| New ID | Pair saved in JSON | Bytes combined | Result |
|---:|---|---|---|
| 259 | `[97, 108]` | `a` + `l` | `al` |
| 260 | `[107, 259]` | `k` + `al` | `kal` |
| 261 | `[260, 97]` | `kal` + `a` | `kala` |

The line break remains byte ID 10. The five held-out characters `"kala\n"` therefore become `[261, 10]`. This explains the reported `5 / 2 = 2.50` characters per token. These IDs belong to the toy vocabulary. The project's Finnish vocabulary assigns different meanings to the same IDs.

## Walk through main() in execution order

### 1. Read the command line

```python
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--text", type=Path, default=Path("data/local/suomi.txt"))
parser.add_argument("--vocab-size", type=int, default=8192)
parser.add_argument("--output", type=Path, default=DEFAULT_TOKENIZER)
args = parser.parse_args()
```

`__doc__` is the description at the top of the file. You see that description when you run `python -m llm.tokenization.train_tokenizer --help`.

| Command-line option | Python expression | What the program receives |
|---|---|---|
| `--text` | `args.text` | A `Path` to the input file, relative to the working directory unless absolute |
| `--vocab-size` | `args.vocab_size` | An integer covering bytes, special tokens and learned tokens together |
| `--output` | `args.output` | A `Path` for the new JSON file |

`argparse` converts the hyphen in `--vocab-size` to an underscore so the value can be accessed as a Python attribute. `DEFAULT_TOKENIZER` comes from `tokenizer.py` and points to `finnish_bpe.json` beside that module.

The guard at the bottom of the script runs `main()` when invoked with `python -m llm.tokenization.train_tokenizer`. Importing the module alone leaves training idle.

### 2. Check paths before doing expensive work

The first check calls `args.output.exists()`. The project already contains the default vocabulary, so running with no arguments normally stops here. The next check calls `args.text.is_file()` to verify the input. In either case `parser.error(...)` prints the usage and exits.

To train a separate 8,192-token vocabulary on the local Finnish sample, choose a new output name.

```bash
python -m llm.tokenization.train_tokenizer \
    --text data/local/suomi.txt \
    --vocab-size 8192 \
    --output data/local/experiments/finnish-8192.json
```

If the input is missing, [prepare_finnish.py](../preprocessing/prepare_finnish.py) is the script for preparing that sample. The large pre-encoded model training files `train.bin` and `valid.bin` already contain token IDs. This script expects readable text.

### 3. Split the text

```python
text = args.text.read_text(encoding="utf-8")
split = int(len(text) * 0.9)
train, valid = text[:split], text[split:]
```

`read_text` loads the entire file into memory as one Python string. `len(text)` counts Unicode code points. For example, `ä` occupies one position in this string and two UTF-8 bytes.

For the miniature example, `int(50 * 0.9)` gives 45. The first slice takes positions 0 through 44. The second begins at 45. The split preserves order and can fall inside a word or document. Only `train` participates in selecting merges.

The SHA-256 printed next fingerprints the complete string re-encoded as UTF-8. Reading in text mode can normalize line endings, so this value can differ from a checksum of the original file bytes.

### 4. Learn the vocabulary and measure time

```python
start = perf_counter()
tokenizer = Tokenizer.train(train, args.vocab_size, progress=True)
print(f"Training time: {perf_counter() - start:.1f} seconds", flush=True)
```

The call enters `Tokenizer.train`, which validates the requested size, calls `learn_merges` and builds a tokenizer from the returned pairs. For 8,192 entries the algorithm must learn `8192 - 259 = 7933` pairs.

`progress=True` prints the current vocabulary size and the winning pair's weighted count at each thousand and at the final target. In the example, the last pair occurs once per training line across nine lines. That is where `latest pair count 9` comes from.

`perf_counter()` measures elapsed time around this call. The printed time excludes reading the text, checking the held-out portion and saving the file. `:.1f` displays one decimal place and `flush=True` sends the line to the log immediately.

### 5. Verify the held-out text

```python
ids = tokenizer.encode(valid)
if tokenizer.decode(ids) != valid:
    raise RuntimeError("Held-out text failed to round-trip")
```

The script checks that the original string survives encoding and decoding exactly, including whitespace. It then reports `len(valid) / len(ids)`. A higher ratio means fewer tokens for that particular text. The ratio alone cannot tell you whether the downstream model will write better Finnish.

### 6. Save, reopen and compare

```python
args.output.parent.mkdir(exist_ok=True, parents=True)
tokenizer.save(args.output)
restored = Tokenizer.load(args.output)
if restored.to_dict() != tokenizer.to_dict():
    raise RuntimeError("Saved vocabulary differs from the learned vocabulary")
```

`parents=True` creates missing parent directories. `exist_ok=True` accepts a directory that already exists. The JSON file itself is opened in exclusive creation mode, so an existing file is protected even if it appeared after the initial check.

Reloading reconstructs the vocabulary. The comparison checks the format, the ordered special tokens and the ordered merges. Finally the script uses the reloaded tokenizer to encode `Koira juoksee metsässä.` as a quick inspection example.

## What to do with the result

Inspect a separately trained vocabulary by passing the same output path to the tokenizer.

```bash
python -m llm.tokenization.tokenizer "Koira juoksee metsässä." \
    --tokenizer data/local/experiments/finnish-8192.json
```

**Keep the vocabulary paired with its encoded data and model.** Two vocabularies of length 8,192 can assign different bytes to token 259. [encode_corpus.py](../preprocessing/encode_corpus.py) records the vocabulary file's SHA-256 in the corpus manifest. [train_epoch.py](../training/train_epoch.py) checks it before training. If you change vocabularies, encode into a separate data directory and start a compatible model run.

| Message | What to check |
|---|---|
| `Choose a new --output path` | Choose a filename that does not exist. |
| `At least 259 tokens are required` | Leave room for all bytes and special IDs. |
| `Only … tokens possible with repeated pairs` | No remaining pair occurs twice. Lower the target or supply more text. |
| `Held-out text failed to round-trip` | Inspect the first difference between the decoded string and `valid`. This check occurs before saving. |
