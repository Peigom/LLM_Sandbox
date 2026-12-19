# Finnish–English Llama pilot

The prepared pilot exercises training, memory use and recovery. Its 10M
tokens are far too few to evaluate the final language capability of a 563M
model. Keep the existing Finnish checkpoints for comparison.

## Run the pilot

From the repository root with the prepared files under data/local/fi-en-pilot, run

```bash
bash llm/training/run_bilingual.sh
```

This initializes a new Llama with 563,354,880 parameters. The 500m preset
has 28 blocks, width 1280 and context 4096. Its two vocabulary matrices
grow with the shared 32,768-token byte BPE. The Finnish-only model and its
tokenized SFT and DPO datasets have a different vocabulary. Retokenize
post-training examples before using them with this model.

The pilot runs one epoch (306 updates), with BF16 autocast, activation
checkpointing, micro-batches of two and an effective batch of eight
sequences. Peak learning rate is 0.0001. The trainer checks validation
and saves at 100-step intervals and the epoch boundary. Ctrl+C requests
a checkpoint. Wait for the pause message, then resume with

```bash
bash llm/training/run_bilingual.sh --resume
```

Inspect checkpoints/llama-fi-en-pilot/{metrics.jsonl,memory.jsonl,samples.json}.
The final samples include Finnish and English prompts. Validation loss is
pooled across both languages. Reserve around 25 GiB of disk for checkpoints.
For a separate experiment set OUT to a fresh directory. Use --micro-batch 1
if GPU memory is tight.

## Reproduce the data

Run these only for a new workspace or a new output directory. The preparation
command refuses to overwrite an existing directory. PyArrow is already
installed in the local environment.

```bash
.venv/bin/python -m pip install pyarrow==26.0.1
.venv/bin/python -m llm.preprocessing.fetch_bilingual
.venv/bin/python -m llm.preprocessing.prepare_bilingual
```

The downloader checks pinned SHA-256 digests, reuses the original Finnish
shard when available and records URLs in data/local/raw/bilingual/sources.json.
The pilot uses one shard per source. Source selection prioritizes small
downloads and is not a representative sample of all crawls.

| Source | Target training share | Pilot training tokens | Validation tokens |
|---|---:|---:|---:|
| [FineWeb-2 fin_Latn](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | 50% | 5,001,087 | 45,143 |
| [Finnish Wikipedia 20231101.fi](https://huggingface.co/datasets/wikimedia/wikipedia) | 10% | 1,000,087 | 12,182 |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | 30% | 3,003,182 | 29,130 |
| [English Wikipedia 20231101.en](https://huggingface.co/datasets/wikimedia/wikipedia) | 10% | 1,000,615 | 5,885 |

Keep the source manifests and consult each dataset's attribution and
redistribution terms before sharing artifacts. Raw and derived data stay
under the ignored data/local directory.

The builder normalizes Unicode, drops documents under 100 characters and
deduplicates by a case-folded whitespace-normalized SHA-256 digest. The same
digest assigns roughly 1% of documents to validation before BPE training.
The tokenizer learns from 12M training characters in the requested proportions.
Each document ends in EOS. Whole documents can slightly exceed token quotas.
Wikipedia shortfalls go to the corresponding language's web source. Insufficient
web data fails preparation. Train blocks are globally reshuffled each epoch.

## Scaling up

The pilot uses 9,959 training documents and 94 validation documents. Expand
the validation set and evaluate each language separately before comparing
generalization. Inspect quality, duplication beyond exact matches and source
diversity before committing to billions of tokens.

1. Fetch more shards using total counts with --fi-web, --fi-wiki, --en-edu
   and --en-wiki. More shards can require tens of GB. The launcher never
   downloads data on its own.
2. Run prepare_bilingual with --tokens 7000000000 and a new --out path after
   checking available data. Use --tokenizer data/local/fi-en-pilot/tokenizer.json
   to hold the vocabulary fixed, or increase --sample-chars for a new BPE.
   Changing the vocabulary requires fresh model weights. Preparation keeps
   document hashes in RAM and streams text and token batches. A failed
   preparation leaves a partial directory without a completed manifest.
3. Set DATA and OUT to the new corpus and checkpoint paths. For a long run
   pass --save-every 2500 --warmup 1000 and preserve those options on resume.
   Check disk capacity for retained optimizer checkpoints every 10,000 steps.
   The earlier [capacity estimates](llama-capacity-plan.md) used a smaller
   vocabulary. Recalculate runtime from actual pilot throughput.

The --mmap option verifies both binary files and maps them privately on CPU.
It preserves the device-side shuffle order and target masks while transferring
only selected batches. The original resident loader remains the default
outside the bilingual launcher.
