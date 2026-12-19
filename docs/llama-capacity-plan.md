# Finnish Llama capacity and training plan

19 December 2026 · Single RTX 5090 · 32,607 MiB (31.84 GiB) reported VRAM

**Start with a 521M pretraining pilot.** A custom 1.485B model completed five
updates, but reserved 30.20 GiB. Treat 1.0B as the next experimental target
after 521M. A larger vocabulary, different optimizer, training stage or
larger resident corpus changes the budget.

## What the last runs used

The most recent run was DPO. While it was active, nvidia-smi showed
17,032 MiB (16.63 GiB) for its process. That is one observation including
cached GPU memory. Neither DPO nor SFT recorded a peak. DPO has since
finished at 1,404 steps with 68.7% held-out preference accuracy. This measures
relative preference, not the fraction of generated answers that are correct.

The last Llama **pretraining** job logged a true PyTorch allocation peak.
See checkpoints/llama-120m/{config.json,result.json,memory.jsonl}.

| Measurement | Value |
|---|---:|
| Parameters | 132,932,352 |
| Peak allocated | 13,547,848,192 bytes (12.62 GiB) |
| Largest sampled allocator reservation | 13.36 GiB |
| Smallest sampled device free memory | 17.16 GiB |
| Allocator retries | 0 |
| Train and validation tokens resident | 1,477,396,975 (2.75 GiB) |
| Training tokens processed over three passes | 3,989,896,959 |
| Wall time including evaluation | 9 h 7 min 24 s |
| Average training tokens per wall second | 121,481 |

Reserved memory includes allocated memory. Do not add them together.
The size label alone is insufficient because input and output embeddings
are separate and both grow with vocabulary size.

## Measured pretraining capacity

Five synthetic optimizer updates per row in fresh processes on this GPU.
The table reports peak PyTorch allocation and reservation in GiB. Speed uses
the median duration of the last three updates. Times are compute-only
projections for processed training tokens. Allow extra time for the data
pipeline, validation, checkpointing and sustained clock changes.

| Parameters | Context | Micro-batch | Allocated | Reserved | Tokens/s | 4B hours | 10B hours |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 132.9M | 1,024 | 8 | 11.58 | 12.36 | 124,483 | 8.9 | 22.3 |
| 318.3M | 2,048 | 2 | 9.05 | 9.49 | 40,949 | 27.1 | 67.8 |
| 521.4M | 4,096 | 1 | 12.60 | 13.87 | 26,176 | 42.4 | 106.1 |
| **521.4M** | **4,096** | **2** | **13.73** | **14.93** | **26,774** | **41.5** | **103.7** |
| 1.016B | 2,048 | 2 | 21.23 | 22.88 | 15,996 | 69.5 | 173.7 |
| 1.308B | 2,048 | 1 | 25.72 | 27.02 | 11,088 | 100.2 | 250.5 |
| 1.485B | 2,048 | 1 | 28.80 | 30.20 | 9,728 | 114.2 | 285.5 |

The 133M short test undershot the real peak by 1.04 GiB. The largest
tested configuration leaves just 1.64 GiB outside PyTorch's reservation
before CUDA and desktop overhead. It is not a demonstrated full-run limit.
For unattended runs, target at most 26 GiB reserved and at least 4 GiB
device free throughout a real pilot, including validation and saving.

### How to interpret and reproduce the measurements

- Used the repository's LlamaLM, backward_batch, BF16 autocast, FP32
  parameters, MyAdamW, gradient clipping at 1.0 and expandable CUDA segments.
  Each step processed 32,768 tokens using gradient accumulation. All models
  above 133M used block gradient checkpointing, which trades compute for VRAM.
- Allocated an int16 CUDA buffer equal to the existing train and validation
  corpus, then used random token inputs and targets, vocabulary 16,384.
  Synchronized CUDA around each update. No evaluation, sampling, model saves
  or data reads were timed. No existing weights were modified.
- The first three model sizes exist in llm/model/llama.py. The larger sizes
  were temporary, in-memory configurations. Their tuples in SIZES order
  (context, width, query heads, KV heads, blocks, hidden width) were
  (2048,1792,28,7,28,4864), (2048,2048,32,8,28,5504) and
  (2048,2048,32,8,32,5504). They are not available as CLI presets.
- Current overnight defaults for 300m and 500m use the 8,192-token vocabulary.
  Explicitly select the 16,384-token files below to match these measurements.

## Memory calculation and the corpus constraint

Each parameter requires 4 bytes for FP32 weights, 4 for gradients and 8 for
Adam moments. BF16 autocast retains those FP32 tensors. The persistent
training state is approximately 16 × parameters / 2^30 GiB. At 521,411,840
parameters that is 7.77 GiB. Add 2.75 GiB for the current corpus and about
3.21 GiB for other peak allocations in the micro-batch 2 test. The result
is 13.73 GiB. Other allocations change with architecture and sequence length.

With a 26 GiB reservation budget, the current 2.75 GiB corpus and roughly
5 GiB for temporary tensors and allocator slack, the rough parameter budget
is (26 − 2.75 − 5) × 2^30 / 16 ≈ 1.22B. This estimate agrees with the
1.016B and 1.308B tests bracketing the chosen budget.

The current loader keeps **all** tokens on CUDA. A combined 10B unique
train and validation tokens costs 18.63 GiB alone. Replacing the present
buffer would raise the 521M micro-batch 2 reservation estimate to
14.93 − 2.75 + 18.63 = 30.81 GiB. A separate validation set beyond 10B
adds more. Repeating epochs on the same tokens does not increase residency.

## Execution plan

1. **Establish a quality baseline.** Freeze a held-out Finnish set covering
   short factual answers, extraction, formatting and repetition. Compare
   SFT and DPO with identical decoding. Check prompt overlap. Track exact
   matches where appropriate and inspect output quality separately from loss.
2. **Run a 521M systems pilot.** Use the current corpus and tokenizer to
   isolate the size change. Run through at least 1,000 updates, validation,
   checkpoint save and a resume test. At measured speed 1,000 updates take
   about 20 minutes before overhead. The command below targets one epoch,
   so interrupt once with Ctrl+C after the pilot checks and allow the trainer
   to save. Repeat with --resume to verify recovery. Inspect memory.jsonl,
   metrics.jsonl, gradient norms and held-out loss. Fall back to micro-batch
   1 if necessary, preserving the effective batch of eight.
3. **Prepare the larger corpus before committing to a long run.** Deduplicate
   and split by document, then move token storage to CPU memory-mapped shards
   and transfer only active batches. Verify identical batch contents, target
   masks, reproducible resume and sustained throughput. Keep vocabulary fixed
   for the first comparison. Rebenchmark any new vocabulary.
4. **Budget the full run.** At 26,774 tokens/s, 7–10B processed tokens take
   about 73–104 compute hours. Budget 4–5 days initially and revise after
   the pilot. At 10B tokens expect about 305,176 updates and up to 30
   retained 10k-step snapshots at roughly 5.83 GiB each. Reserve about
   200 GiB for model files in addition to the data. Check validation trends
   and generation quality at matched token counts before extending training.
5. **Decide on scaling.** If the 521M run improves held-out quality and
   more data and runtime are available, add the 1.016B preset and repeat
   the pilot. Reprofile SFT and DPO separately before using a larger model.
   Their current trainers do not enable block checkpointing or micro-batch
   accumulation. Begin with one example or preference pair per step and
   measure peak memory at maximum length.

### Optional pilot command

Run from the repository root on an idle GPU. This starts fresh pretraining.
The output path is deliberately separate from prior runs.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True .venv/bin/python -u -m llm.training.train_epoch \
  --architecture llama --size 500m --gradient-checkpointing \
  --tokenizer llm/tokenization/finnish_bpe16384.json --data data/local/fin-bpe16384 \
  --batch 8 --micro-batch 2 --epochs 1 --lr 0.0001 --warmup 1000 \
  --save-every 500 --out checkpoints/llama-500m-pilot
```
