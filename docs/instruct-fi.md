# Finnish instruction data for Llama 120M

The pilot uses [Finnish-NLP's machine-translated Dolci Instruct SFT](https://huggingface.co/datasets/Finnish-NLP/dolci-instruct-sft-fi)
(ODC-By per the dataset card). Keep the source attribution with derived data.
Run from the repository root with Python 3.12. PyArrow is only needed for preparation.

```bash
.venv/bin/python -m pip install pyarrow==26.0.1
mkdir -p data/local/raw/dolci-fi
curl -fL --retry 2 https://huggingface.co/datasets/Finnish-NLP/dolci-instruct-sft-fi/resolve/416093ef575ab0b654a3222e746236cbea244948/data/dolci-instruct-sft-fi.parquet -o data/local/raw/dolci-fi/train.parquet
.venv/bin/python -m llm.preprocessing.prepare_instruct
```

This regenerates train.jsonl, validation.jsonl and summary.json under
`data/local/instruct-fi/`. Use `--output PATH` for another destination.
The fixed shuffle uses seed 42. The first 21,000 eligible single-turn pairs
are reshuffled before splitting. We exclude Multilingual and Hardcoded Data,
cap Safety at 5% of the combined set and skip empty or oversized pairs.
Prompts are unique after Unicode normalization, case folding and whitespace
normalization. Similar questions may still occur in both splits. No automatic
fact checking or language verification is performed.

Each JSON line includes the original ID, domain, trimmed question and answer,
input_ids and answer_start. Use prompt_text() for generation with BOS.
The role labels use ordinary Finnish tokens. The full sequence includes EOS
and fits within 512 tokens. For manually shifted next-token training use

```python
ids = row["input_ids"]
inputs = ids[:-1]
targets = ids[1:]
targets[:row["answer_start"] - 1] = [-100] * (row["answer_start"] - 1)
```

Pad targets with -100 and use cross entropy with ignore_index=-100.
The last prompt token predicts the first answer token. EOS is supervised.
Keep examples independent and use validation only for evaluation.
