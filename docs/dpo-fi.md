# Finnish direct preference optimization

Run from the repository root with the prepared data and completed SFT checkpoint.

```bash
.venv/bin/python -m llm.training.train_dpo
```

The trainer loads checkpoints/llama-120m-sft/best.pt, scores both answers
for every prompt with the initial model under no_grad, then updates that same
model using the cached reference scores. This uses one model on the GPU.
The first phase can take several minutes. Scores are recomputed on each run.

Defaults are --epochs 1 --batch 8 (pairs) --lr 1e-6 --beta 0.1 --seed 42.
Use --output with a fresh directory for another run. There is no resume.
The default checkpoints/llama-120m-dpo directory holds config.json,
metrics.jsonl, best.pt (lowest validation loss among DPO epochs) and final.pt.
Both checkpoints use the SFT chat template and EOS stopping.

```bash
.venv/bin/python -m llm.inference.sample_epoch "Luettele kolme väriä." \
    --checkpoint checkpoints/llama-120m-dpo/best.pt --seed 42 --length 80
```

Compare against checkpoints/llama-120m-sft/best.pt with identical settings.
Each reward is beta times the change in summed answer log probability from
the SFT reference, including EOS. Margin is chosen reward minus rejected
reward. Accuracy counts strictly positive margins, so the initial ties give
zero accuracy and loss log(2). Training metrics accumulate within an epoch.
Validation uses all held-out pairs. Check actual generations separately.
A positive margin can occur even if both responses become less likely.

## Rebuild the dataset

The raw source is [Finnish-NLP's translated UltraFeedback](https://huggingface.co/datasets/Finnish-NLP/ultrafeedback_deepl_sft_dpo_filtered).
Rebuilding requires PyArrow and both [SFT splits](instruct-fi.md). These commands
replace the local raw file and derived splits.

```bash
mkdir -p data/local/raw/ultrafeedback-fi
url=$(.venv/bin/python -c 'from llm.preprocessing.prepare_dpo import SOURCE; print(SOURCE)')
curl -fL --retry 2 "$url" -o data/local/raw/ultrafeedback-fi/train.parquet
.venv/bin/python -m llm.preprocessing.prepare_dpo
```

The pinned source marks all prompts and accepted responses as Finnish.
We filter rejected answers by language tag, remove empty or equivalent
responses, and exclude normalized duplicate prompts including SFT overlaps.
Both branches must fit within 1024 tokens without truncation. Seed 42
determines the 95/5 split. Inspect data/local/dpo-fi/summary.json for counts.
Translation quality and preference labels have not been manually verified.
