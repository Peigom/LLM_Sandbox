# A Finnish language model from scratch

[Prepare and train the Finnish–English Llama pilot](docs/bilingual.md) with a shared 32,768-token vocabulary and CPU-mapped data.

The Finnish language model lives in [llm/](llm/). Run Python commands
from the repository root with the virtual environment active. Use
`python -m` so Python can resolve imports across packages.

| Directory | Purpose |
|---|---|
| [llm/model/](llm/model/) | Transformer architecture |
| [llm/tokenization/](llm/tokenization/) | Finnish BPE tokenizer, vocabulary and vocabulary training |
| [llm/preprocessing/](llm/preprocessing/) | Corpus preparation and encoding |
| [llm/training/](llm/training/) | Training, validation, optimizers and overnight launcher |
| [llm/inference/](llm/inference/) | Generate text using the tokenizer embedded in a checkpoint |
| [tests/](tests/) | Main pipeline tests |
| [experiments/](experiments/) | Optional Word2Vec, small Transformer and optimizer examples |
| `data/local/` and `checkpoints/` | Local corpora and saved runs, ignored by Git |

The main pipeline has no dependency on `experiments/`. For inference alone,
you need PyTorch, the model, tokenization and inference packages, and a
trained checkpoint. The root `run_overnight.sh` forwards to
[the training launcher](llm/training/run_overnight.sh). See the
[overnight guide](docs/overnight%20training.md) for recovery instructions.

```bash
.venv/bin/python -m unittest discover -s tests  # main pipeline
.venv/bin/python -m unittest discover           # includes experiments
```

## Start the 120M Transformer with QK normalization

Use `bash run_overnight.sh --stable` to start or resume in
`checkpoints/transformer-120m-qknorm/`. The plain launcher still selects
the original recovery run. See the [stability settings and monitoring guide](docs/overnight%20training.md#fresh-120m-transformer-with-qk-normalization)
before choosing a run.

## Llama-style Finnish decoder

Choose `--architecture llama` in `llm.training.train_epoch` for a new model.
The original Transformer remains the default. Both use the same
next-token loss, optimizer, scheduler, and checkpoint format. A checkpoint
without an architecture field is treated as an original Transformer.
Start the Llama-style model with fresh weights. It cannot load the original
Transformer weights or Meta checkpoints.

| Preset | Context | Width | Blocks | Query / KV heads | SwiGLU width | Default parameters |
|---|---:|---:|---:|---:|---:|---:|
| tiny | 64 | 64 | 2 | 4 / 2 | 192 | 1,147,200 |
| 15m | 256 | 384 | 8 | 6 / 2 | 960 | 18,291,072 |
| 120m | 1,024 | 768 | 16 | 12 / 4 | 2,240 | 132,932,352 |
| 300m | 2,048 | 1,024 | 24 | 16 / 4 | 3,008 | 301,515,776 |
| 500m | 4,096 | 1,280 | 28 | 20 / 5 | 3,392 | 500,440,320 |

[llama.py](llm/model/llama.py) applies pre-attention and pre-MLP RMSNorm,
causal grouped-query attention with rotary query/key positions, and a
SwiGLU feed-forward layer. Each branch adds its output to the residual
stream. The final RMSNorm feeds a separate vocabulary projection. All
linear maps are bias-free. See [layers](llm/model/layers/) for the math.

The `120m` Llama preset uses 16,384 Finnish BPE tokens. The preset name
stays the same. The larger embedding and output layers bring the total to
132.9M parameters. Other presets still use 8,192 tokens.

To prepare the 120m Llama data on a new machine, run the following once
after preparing the raw Finnish corpus. The 16K tokenizer is included.

```bash
.venv/bin/python -m llm.preprocessing.encode_corpus \
    --tokenizer llm/tokenization/finnish_bpe16384.json --out data/local/fin-bpe16384
```

Run the preview at any time. Start only after the current training service
has stopped. Both launch modes use the same systemd unit, `fin-120m`.

```bash
bash run_overnight.sh --llama --check
bash run_overnight.sh --llama
sudo journalctl -fu fin-120m
```

The default 120M Llama launcher uses an effective batch of 32 in groups of 8, a
1,000-update warmup to 0.0001, and three epochs. It starts from scratch
in `checkpoints/llama-120m/` on first launch and resumes that directory on
later launches. The next 06:50 Helsinki pause still applies. The original
run's validation-based recovery pause only applies to runs started with
`--from-best`.

Once a best checkpoint exists, the sampler detects the architecture.

```bash
.venv/bin/python -m llm.inference.sample_epoch "Suomen pääkaupunki on" \
    --checkpoint checkpoints/llama-120m/best.pt --device cpu
```

The current corpus contains no EOS labels. Keep the default fixed token
count for these runs. For a model trained with EOS labels, `--stop-at-eos`
allows early stopping while `--length` still limits the number of new tokens.

## Larger models and recurrence

The following previews print the launch commands without starting training.
Remove `--check` from **one** command to start or resume it when the
`fin-120m` service is idle. The original no-flag command still selects the
Transformer recovery run. Each new architecture starts from fresh weights.

```bash
bash run_overnight.sh --llama --size 300m --check
bash run_overnight.sh --hybrid --size 300m --check
bash run_overnight.sh --hybrid --size 500m --check
bash run_overnight.sh --recurrent --size 300m --iterations 2 --check
```

| Mode | Context | Parameters | Checkpoint directory under `checkpoints/` |
|---|---:|---:|---|
| Llama 300M | 2,048 | 301,515,776 | `llama-300m/` |
| Hybrid 300M | 2,048 | 301,738,400 | `hybrid-300m/` |
| Hybrid 500M | 4,096 | 502,700,004 | `hybrid-500m/` |
| Recurrent depth 300M, two passes | 2,048 | 301,515,776 | `recurrent-300m-x2/` |

**Hybrid** uses three [gated delta layers](llm/model/layers/gated_deltanet.py)
followed by one full attention layer in each group of four. The delta layers
decay a per-head memory, write a correction to its predicted value, then
read the updated memory. They use a causal convolution and narrower SwiGLU
layers to keep the parameter count close to Llama. The PyTorch scan solves
for updates in chunks of 64 tokens and resets memory for each input sequence.
Generation recomputes the window each time. There is no persistent inference
cache or fused GPU kernel. See the [Gated DeltaNet paper](https://arxiv.org/abs/2412.06464)
for the recurrence.

**Recurrent depth** repeats the middle half of the Llama blocks with shared
weights. At 300M, six input blocks, twelve shared blocks executed twice and
six output blocks give 36 block evaluations with 24 unique blocks. The pass
count is saved in each checkpoint. Changing it during training selects a
different run directory in the launcher. To experiment at inference, use

```bash
.venv/bin/python -m llm.inference.sample_epoch "Aamulla metsässä" \
    --checkpoint checkpoints/recurrent-300m-x2/best.pt --iterations 3 --device cpu
```

The hybrid and recurrent launchers default to 300M. Llama defaults to 120M.
All three support 120M, 300M and 500M. At 300M the launcher uses 16 sequences
in micro-batches of 2. At 500M it uses 8 sequences one at a time. Both keep
32,768 tokens per full update and enable activation checkpointing to save
memory by recomputing blocks during backward. These are starting settings,
with GPU speed and peak memory still to be measured. For direct use of
`llm.training.train_epoch`, choose `--architecture hybrid` or
`--architecture recurrent`. The trainer also accepts `--size tiny` and
`--size 15m`, and `--no-gradient-checkpointing` disables recomputation.

## Original Transformer overnight 120M run over VS Code Remote SSH

Open a terminal connected to the Ubuntu machine with the RTX 5090. Run
these commands as your normal user. The launcher uses the project venv.

```bash
cd ~/sandbox
bash run_overnight.sh --check  # optional, prints the command without launching
bash run_overnight.sh          # start or resume
sudo journalctl -fu fin-120m
```

Look for `Starting from` or `Resuming after step`, then an increasing step number. Press Ctrl+C to exit the log viewer. You can then
disconnect SSH, close VS Code or shut down the client computer.

The launcher asks for sudo to start a temporary system service and
request a sleep and idle inhibitor. It switches back to your user before
running Python. Keep the GPU computer powered on. The service runs
independently of your SSH login and releases the inhibitor on exit.
It does not restart automatically on reboot.

```bash
# After reconnecting
cd ~/sandbox
tail -f checkpoints/fin-120m-recovery/metrics.jsonl
# For startup errors or an exit message
sudo journalctl -u fin-120m -n 30 --no-pager
# To pause training and save, only when you want to stop
sudo systemctl stop fin-120m
```

If still running at the next **06:50 Helsinki time**, training pauses and
saves. Run `bash run_overnight.sh` again to continue from `latest.pt`.
It restores the optimizer, update number and shuffle position. Interrupted
full validation restarts from the beginning of that validation split.
A completed run has a `result.json` and the launcher leaves it alone.

The first launch loads `checkpoints/fin-120m/best.pt` at step 30,000 with a fresh
optimizer and continues the original data order. It writes only to `checkpoints/fin-120m-recovery/`
for model outputs, keeping the previous 18M experiment separate.

- 120,485,376 parameters, 16 layers, 12 heads, width 768 and MLP width 3,072.
- Three reshuffled passes with 32 sequences of 1,024 tokens per batch.
  Each update accumulates gradients from two micro-batches of 16.
  The current corpus gives 45,880 updates per epoch and 137,640 in total.
- BF16 autocast, FP32 parameters, MyAdamW, gradient norm clipped at 1.
  Warm up for 1,000 updates to 0.0001, then decay to 0.00001 by step 137,640.
- Checkpoint at step 30,500, every 2,500 updates and each epoch boundary.
  Keep numbered snapshots every 10,000 updates. Pause after three consecutive
  validation probes more than 20% above the best loss.
  `best.pt` tracks the lowest loss on a fixed validation sample.
  `latest.pt` includes the optimizer. `final.pt` is the completed model.
- `metrics.jsonl` records loss, speed, learning rate and GPU temperature.
  Each epoch has a full validation report (`epoch-1.json`, etc.) and
  four Finnish generations (`samples-1.json`, etc.).

```bash
.venv/bin/python -m llm.inference.sample_epoch "Aamulla metsässä" --checkpoint checkpoints/fin-120m-recovery/best.pt
```

## One epoch on the large Finnish corpus

Use the project environment with `source .venv/bin/activate`. The current
run uses the existing 8,192-token vocabulary and the raw FineWeb2 Finnish
text export in `data/local/raw/fin_Latn/train/004_00002.txt`. It applies
no additional text filters. The original source includes web noise and
adult material, which the model can reproduce.

```bash
# Follow the live run (Ctrl+C stops only the log viewer)
tail -f checkpoints/fin-18m-epoch1/metrics.jsonl

# Generate with the best checkpoint once it exists
python -m llm.inference.sample_epoch "Aamulla metsässä" --length 100
```

`llm/preprocessing/encode_corpus.py` runs once and writes compact 16-bit ID files and a
manifest to `data/local/fin-bpe8192/`. It verifies the source checksum,
splits at a blank line near 90% by byte count and encodes chunks in order.
Reuse these files for subsequent runs. The small-corpus scripts load whole
files into RAM, so avoid passing the 6.49 GB export to them.

`llm/training/train_epoch.py` loads those IDs into GPU memory and shuffles 256-token
blocks. Each next-token target is used once, including the final partial
block. The model starts with random weights and learns its embeddings
jointly. It uses BF16 autocast with FP32 parameters, batches of 128, gradient
clipping, MyAdamW, an 800-step warmup and cosine learning-rate decay.

`best.pt` is selected on a fixed sample of 1,024 held-out blocks.
`latest.pt` includes the optimizer for resuming an interrupted run with
`python -m llm.training.train_epoch --resume`. The final model goes to `final.pt`.
`result.json` reports its loss on the full validation split, and
`samples.json` contains example outputs. Run a fresh experiment only with
a new output path, e.g. `python -m llm.training.train_epoch --out checkpoints/another-run`.

## Inspect the trained 8,192-token Finnish vocabulary

```bash
source .venv/bin/activate
python -m llm.tokenization.tokenizer "Koira juoksee metsässä."
python -m llm.tokenization.tokenizer "koirallakin"
```

The second example splits into `koi`, `ra`, `lla`, `kin`. Each token is a
byte sequence. IDs 0–255 represent individual bytes, 256–258 are reserved
for PAD, BOS and EOS, and 259–8191 are the learned merges. The position
of each pair in `llm/tokenization/finnish_bpe.json` determines its ID and merge priority.
Look at `simple_bpe` in `tests/test_tokenizer.py` first for the teaching version.
The faster implementation in `llm/tokenization/tokenizer.py` updates counts only for affected
pieces. It preserves whitespace, punctuation, casing and unseen UTF-8 input.

### Reproduce the vocabulary

The corpus comes from [HuggingFaceFW/FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
(ODC-By 1.0), subset `fin_Latn`, training split. The preparation script
uses curl to cache 32 pages of 100 rows spaced 900,000 rows apart. It
keeps records labeled Finnish with score ≥ 0.95, filters by length and
letter content, normalizes to NFC and removes duplicates. Web text can
still include foreign phrases, personal information or explicit content.
The source can change. Keep the cached files for exact reproduction.

```bash
# Only needed if data/local/suomi.txt is absent
python -m llm.preprocessing.prepare_finnish

# Save a new file to preserve the trained tokenizer
python -m llm.tokenization.train_tokenizer --vocab-size 8192 --output another_bpe.json
```

The original 3,145 documents produced 10,811,245 characters. BPE learns
from the first 90%. The held-out 1,081,125 characters encoded as 308,157
tokens and decoded exactly. Corpus SHA-256 is
`0939d1a0ccfa0aa2cde7c198c724fcb8025f5ad71d36da10612cbda413eba536`.

### Use BPE with the Transformer

```bash
python -m experiments.simple_transformer.train --text data/local/suomi.txt --tokenizer llm/tokenization/finnish_bpe.json \
    --size 15m --device cuda --steps 10 --batch 4
```

The `15m` architecture has 18,227,968 parameters with 8,192 embeddings.
The context is now 256 BPE tokens. Saved checkpoints include the merge
table. Omit `--tokenizer` to reproduce the original character experiments.

## GPU quick start on Ubuntu

From the project directory, activate the local Python environment in each new
terminal. In VS Code, choose **Python: Select Interpreter** and select
`.venv/bin/python`.

```bash
source .venv/bin/activate
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
python -m experiments.simple_transformer.train --device cuda --size 15m --steps 10 --batch 4
```

The training command requires CUDA. It prints the device and parameter count
before training. Checkpoints are only written when you pass `--save`.

To set up a fresh environment on another machine with Python 3.12 and a
compatible NVIDIA driver, run these commands once in the project directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy
```

## Compare CBOW and Skip-gram embeddings

Both models learned 384 numbers for each observed BPE token. Inspect the
saved models with the virtual environment active. A leading space denotes
a word start in this tokenizer.

```bash
python -m experiments.word2vec.neighbors " Helsinki"
python -m experiments.word2vec.neighbors "ssa"
python -m experiments.word2vec.neighbors " metsä" --out checkpoints/embeddings-2epochs
```

The command averages cosine scores across seeds over observed token IDs.
For ` Helsinki`, the nearest other token was ` Vantaa` in CBOW and ` Turku`
in Skip-gram at four epochs. For `ssa`, both returned `sta`. The uncurated
vocabulary contains fragments, ambiguous forms and some non-Finnish text.

### Explore the embeddings with UMAP

Open [embedding-map.html](experiments/word2vec/embedding-map.html) in a browser. It works offline.
Search for `Helsinki`, `kaksi`, `ssa` or a numeric token ID. The ␣ symbol
represents a leading space. Switch models while keeping the selected token,
then use **Zoom to token** to inspect a dense group. Each dot is one of
the 8,113 token IDs observed in training. The 79 unseen IDs are omitted.

The colors distinguish BPE pieces that start with a space from those that
do not. CBOW separates these two types particularly clearly. The orange
points come from the selected token and its five closest neighbors in the
original embeddings. For example, both models retrieve Finnish cities for
`␣Helsinki`. Closely packed points may overlap at the default zoom.

[visualize_embeddings.py](experiments/word2vec/visualize_embeddings.py) normalizes each input
vector separately within each seed. It concatenates the three normalized
vectors for a token and divides by the square root of three. The dot product
of two such rows equals their mean cosine across seeds, matching
`experiments/word2vec/neighbors.py`. Each model gets an independent UMAP fit with 20 neighbors,
minimum distance 0.12 and random seed 42. The semantic test groups play no
role in fitting the maps. Coordinates and axis directions are arbitrary.

For each token, the script measures how many of the original ten nearest
neighbors also occur in its ten closest points in 2D. The four-epoch
mean overlap was 23.2% for CBOW and 11.1% for Skip-gram. This describes
projection fidelity. Use the cosine rankings for exact comparisons.

To regenerate the map from the saved checkpoints, run

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments.word2vec.visualize_embeddings
```

The first run also caches coordinates and neighbor scores in
`checkpoints/embeddings/umap.json`. Use `--reuse` to rebuild from that cache
only when the checkpoints and tokenizer are unchanged. To explore the
shorter runs, use a separate output path.

```bash
python -m experiments.word2vec.visualize_embeddings --out checkpoints/embeddings-2epochs --output embedding-map-2epochs.html
```

### Experiment results on the RTX 5090

Each cell averages seeds 42, 43 and 44. Higher scores are better.
The two-epoch repeat checks sensitivity to training duration after Skip-gram
validation loss started increasing in epoch three.

| Epochs | Model | Real context preferred | Same word group | Paired ending |
| ---: | --- | ---: | ---: | ---: |
| 2 | CBOW | 56.0% | 56.7% | 44.4% |
| 2 | Skip-gram | 59.5% | 69.2% | 40.3% |
| 4 | CBOW | 53.5% | 65.0% | 34.7% |
| 4 | Skip-gram | 59.3% | 77.5% | 27.8% |

- **Context** compares a center's cosine similarity to a real neighbor
  versus a token at the same offset in a shuffled held-out window. Ties
  count half. Random expectation is 50%. The windows overlap.
- **Word groups** asks whether the closest of the other 39 hand-picked
  word or stem tokens belongs to the same group. There are eight groups of
  five, giving a random score of 4/39. At four epochs CBOW got 26, 24 and
  28 correct. Skip-gram got 32, 31 and 30.
- **Endings** asks whether the closest of 23 other endings is the given
  token's Finnish vowel-harmony counterpart. Random expectation is 1/23.
  Four-epoch counts were 9, 8 and 8 for CBOW and 6, 6 and 8 for Skip-gram.
  These are token strings, without grammatical annotation. The small probes
  measure local similarities and cannot establish general language ability.

### How to repeat the comparison

```bash
python -m experiments.word2vec.train_embeddings --out checkpoints/repeat
python -m experiments.word2vec.evaluate_embeddings --out checkpoints/repeat
python -m experiments.word2vec.train_embeddings --epochs 2 --out checkpoints/repeat-2epochs
python -m experiments.word2vec.evaluate_embeddings --out checkpoints/repeat-2epochs
```

The corpus split matches BPE training. The evaluation drops the rest of the
document cut by the split. Each full window uses five tokens on each side
of a center. Windows stop at blank lines, leaving 2,583,328 training and
300,865 validation centers. Within a seed, both methods start with identical
input and output matrices and use the same shuffled batches of 2,048 centers,
our AdamW implementation, learning rate 0.003 and full softmax over 8,192 IDs.

CBOW averages the context vectors to predict one center. Skip-gram scores
all ten neighbors using one softmax per center, so the loss is the average
of ten pair losses. This reuses the same logits even for repeated neighbors.
The losses correspond to different questions. Compare them across epochs
within one method. The shared evaluations use only the frozen input table.

The four-epoch runs averaged 7.03 seconds for CBOW and 5.77 for Skip-gram,
excluding tokenization, validation and saving. The original outputs live in
`checkpoints/embeddings/` and `checkpoints/embeddings-2epochs/` (ignored by Git).
Each contains `config.json`, `results.json`, evaluation data and six checkpoints.
Each checkpoint contains the two matrices `E` and `W`, seed, method and loss
history. The Transformer continues to use its original initialization.

```python
import torch

run = torch.load("checkpoints/embeddings/skipgram-42.pt", weights_only=True)
print(run["E"].shape)  # 8192 x 384
print(run["E"][2134])  # input vector for " Helsinki"
```

## 1. See one update

Run the CPU demo and tests with the virtual environment active.

```bash
python -m experiments.optimizer_demo.demo
python -m experiments.optimizer_demo.demo --momentum 0.9
python -m unittest -v
```

The prompt is always **Koira**. We assign a trainable score to each of three
possible next words. The example teaches the target **haukkuu**. The first
step uses a learning rate of 0.3.

| Word | Initial probability | Gradient | New score | New probability |
| --- | ---: | ---: | ---: | ---: |
| haukkuu | 33.33% | -0.6667 | 0.20 | 40.30% |
| naukuu | 33.33% | 0.3333 | -0.10 | 29.85% |
| lentää | 33.33% | 0.3333 | -0.10 | 29.85% |

Cross-entropy loss is the negative log probability of the target. For these
scores its gradient is the predicted probability minus 1 for the target,
and the predicted probability for each other candidate. PyTorch calculates
these derivatives in `loss.backward()`. Our `step()` decides how to use them.

Open `llm/training/optimizers.py` and follow `param -= lr * direction`.
The `-=` operator updates the model's parameter in place. For the first score,
the arithmetic is `0 - 0.3 * (-2/3) = 0.2`. Updating under `torch.no_grad()`
keeps the update itself out of the computation graph. Clear the gradients
before each new batch because backward calls accumulate them.

## 2. Change the optimizer

- **SGD** subtracts the current gradient multiplied by the learning rate.
- **Momentum** remembers a velocity. Each step computes
  `velocity = momentum * velocity + gradient`, then uses velocity as the
  direction. Run the two demos above and look for the first step where
  the probabilities differ. Why is step one identical?
- **AdamW** tracks moving averages of gradients and squared gradients.
  After correcting for their initial zeros, it divides the first average
  by the square root of the second plus a small epsilon. This adjusts the
  update separately for each weight. Weight decay shrinks the weights separately.

These are our implementations of established algorithms. PyTorch provides
tensor operations, automatic differentiation, gradient clearing and state
serialization. The tests use PyTorch's built-in optimizers as references.
See [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
and the [weight decay paper](https://arxiv.org/abs/1711.05101).

## 3. Train the Finnish Transformer

```bash
python -m experiments.simple_transformer.train --optimizer sgd --lr 0.03
python -m experiments.simple_transformer.train --optimizer momentum --lr 0.03
python -m experiments.simple_transformer.train --optimizer adamw
python -m experiments.simple_transformer.train --size 15m --steps 2 --batch 1
```

All runs use seed 42. Each character, including ä, ö, spaces and newlines,
gets its own integer ID. The input `koi` has the targets `oir`. The attention
mask prevents each position from reading later characters. The model learns
token and position embeddings, causal attention and feed-forward layers.

The default model has 106,752 parameters with the included alphabet. The
larger model has 15,097,600. The default 200 steps are a learning exercise.
We evaluate on fixed windows from the first 90% and last 10% of the text.
A falling training loss alongside rising validation loss suggests memorization.
The short sample is much too small to teach fluent Finnish.

For a longer experiment, supply your own Finnish UTF-8 text file. The loader
reads it into RAM, so start with a small excerpt. It trusts the input language.
Choose a prompt made of characters in that file. With CUDA PyTorch installed
you can run a short GPU check in your virtual environment.

```bash
python -m experiments.simple_transformer.train --device cuda --size 15m --steps 10 --batch 4
python -m experiments.simple_transformer.train --device cuda --size 15m --text data/local/suomi.txt --tokenizer llm/tokenization/finnish_bpe.json \
    --prompt "Koira" --steps 1000 --batch 16 --save checkpoints/first.pt
```

The second command uses the prepared Finnish sample. Saving is opt-in and
refuses to overwrite a checkpoint. Without `--save`, training ends after
printing a sample.
