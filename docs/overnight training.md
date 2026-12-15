# Overnight training for the Finnish 120M model

Open a terminal in **VS Code Remote SSH** on the Ubuntu computer with the RTX 5090. The launcher uses the project's Python virtual environment automatically.

## Fresh 120M Transformer with QK normalization

From the repository root, preview with `bash run_overnight.sh --stable --check`.
Start or resume this separate run with

```bash
bash run_overnight.sh --stable
sudo journalctl -fu fin-120m
```

Keep `--stable` on subsequent launches. Omitting it selects the old recovery
run. The first launch starts with fresh weights and optimizer state in
`checkpoints/transformer-120m-qknorm/`. Existing checkpoints without QK
normalization remain available to the sampler. They cannot initialize this
run through `--resume` or `--from-best`.

The preset applies per-head RMSNorm to queries and keys after projection,
before any rotary positions. It leaves values unchanged. It uses AdamW with
weight decay 0.1 for matrices and 0 for biases and normalization scales,
a 1,000-step warmup to 0.0001, and micro-batches of 8 for 32 sequences per
update. The 06:50 pause and three-epoch schedule still apply.

Validation probes run after 500 updates, every 1,000 steps and at epoch
boundaries. Three consecutive probe losses more than 5% above the best
trained checkpoint pause the run after saving. Inspect both logs before
resuming a paused run.

```bash
tail -f checkpoints/transformer-120m-qknorm/metrics.jsonl
tail -1 checkpoints/transformer-120m-qknorm/attention.jsonl | python -m json.tool
```

The metrics include the mean and maximum global gradient norm before
clipping over the reporting interval. The attention log contains Q/K
projection weight norms, mean attention entropy in nats, the fraction of
head/query pairs assigning over 99% probability to a single key and the
largest sampled logit. These diagnostics use up to 32 query positions on
the first sequence of the fixed probe. Recurrent passes have repeated layer
names. Gated delta layers use their own normalization and have no softmax
attention to measure.

The same flag combines with `--llama`, `--hybrid` and `--recurrent`, adding
`-qknorm` to their respective output directories.

## Choose the model

For the [larger models and recurrence](../README.md#larger-models-and-recurrence),
preview with `bash run_overnight.sh --llama --size 300m --check`,
`bash run_overnight.sh --hybrid --size 500m --check` or
`bash run_overnight.sh --recurrent --size 300m --iterations 2 --check`.
Remove `--check` to launch one run. Use the same flags to resume.
Check the preview’s `--out` path for metrics and checkpoints.

The commands below recover the **original Transformer**. For the separate
Llama-style model, see the [Llama instructions](../README.md#llama-style-finnish-decoder).
Use `bash run_overnight.sh --llama --check` to preview and
`bash run_overnight.sh --llama` to start or resume. Its outputs live in
`checkpoints/llama-120m/`. Both modes share one service, so only one run
can be active through this launcher.

## Start or resume training

The first launch loads `checkpoints/fin-120m/best.pt` at step 30,000 with a fresh optimizer. It continues the same epoch and data order. Subsequent launches restore the recovery run’s `latest.pt`, including optimizer state and learning rate progress. The original run stays untouched.

Training also pauses after three consecutive validation probes more than 20% above the best loss. Check the metrics before resuming after this pause.

```bash
cd ~/sandbox && bash run_overnight.sh
```

Run this as your normal user. Enter your sudo password if prompted. The launcher uses sudo to start a temporary system service and block automatic sleep. Python runs as your user.

To preview the command **without starting training**, use this instead.

```bash
cd ~/sandbox && bash run_overnight.sh --check
```

## Confirm startup and disconnect

```bash
sudo journalctl -fu fin-120m
```

Look for `Starting from` at step 30,000 or `Resuming after step`, then an increasing step number.

Press **Ctrl+C** to exit the log viewer. You can now disconnect SSH, close VS Code or turn off the client computer. **Keep the GPU computer powered on.** The service runs independently of SSH. It does not restart automatically after a reboot.

## Check progress after reconnecting

Follow the training metrics, including loss, tokens per second and GPU temperature.

```bash
cd ~/sandbox
tail -f checkpoints/fin-120m-recovery/metrics.jsonl
```

Watch GPU usage in a second terminal.

```bash
watch -n 2 nvidia-smi
```

Press **Ctrl+C** to exit either viewer without stopping training. If the metrics file has not appeared or the run has stopped, check the last 30 service log lines.

```bash
sudo journalctl -u fin-120m -n 30 --no-pager
```

## Pause and save

Only run this when you want training to stop. Disconnecting SSH does not require this step.

```bash
sudo systemctl stop fin-120m
```

If training is still running at the next **06:50 Helsinki time**, it saves and pauses automatically. To continue from `latest.pt`, run the same launch command again.

```bash
cd ~/sandbox && bash run_overnight.sh
```

The launcher leaves a completed run alone. If full validation was interrupted, that validation pass starts again when you resume.

## Check the results

After all three epochs finish, view the final validation loss, perplexity and generated Finnish samples.

```bash
cd ~/sandbox
cat checkpoints/fin-120m-recovery/result.json
cat checkpoints/fin-120m-recovery/samples.json
```

You can also read the first epoch's results in `epoch-1.json` and `samples-1.json` in the same folder. Later epochs use the corresponding epoch number.

## Generate Finnish text

Once `best.pt` exists, try a Finnish prompt. Replace the quoted text to try another prompt.

```bash
cd ~/sandbox
.venv/bin/python -m llm.inference.sample_epoch "Suomen pääkaupunki on" \
    --checkpoint checkpoints/fin-120m-recovery/best.pt
```

## Run settings

The launcher uses `--batch 32 --micro-batch 16` and enables expandable CUDA memory segments. It accumulates gradients across two forward and backward passes before clipping gradients and updating the weights once. Validation also processes up to 16 sequences at a time.

You can reduce `--micro-batch` to 8 in `llm/training/run_overnight.sh` if memory is still tight. Keep `--batch 32` when resuming this checkpoint.

| Setting | Value |
|---|---|
| Parameters | 120,485,376 |
| Finnish BPE vocabulary | 8,192 tokens |
| Transformer | 16 layers, 12 heads, embedding width 768, feed-forward width 3,072 |
| Batch | 32 sequences of 1,024 tokens |
| Training | 3 reshuffled epochs, 137,640 updates, about 4.51 billion tokens |
| Optimizer | MyAdamW with gradient norm clipped at 1 |
| Learning rate | 1,000 warmup steps to 0.0001, then cosine decay to 0.00001 |
| Precision | BF16 autocast with FP32 weights |
| Checkpoints | Step 30,500, every 2,500 steps and each epoch boundary |
| Evaluation | Full validation and four Finnish samples after each epoch |

All outputs go to `checkpoints/fin-120m-recovery/`. The previous 18M model stays in its own folder.

| File | Purpose |
|---|---|
| `best.pt` | Best probe weights and optimizer state |
| `step-N.pt` | Full snapshot every 10,000 steps, starting at 30,000 |
| `latest.pt` | Model and optimizer state for resuming training |
| `final.pt` | Model after the last epoch |
| `metrics.jsonl` | Progress and performance log |
| `result.json` | Final metrics and confirmation that training finished |
