# A Finnish language model from scratch

Start with three numbers in `demo.py`. Then use the same optimizer on the
Transformer in `train.py`. Both examples start with fresh parameters. The only
training text supplied here is Finnish, written for this exercise. There are
no pretrained weights, downloaded datasets or pretrained tokenizers.

## GPU quick start in VS Code

Open this folder in VS Code, press **Ctrl+Shift+P** and choose
**Dev Containers: Reopen in Container**. The container runs your local
`pbtfgpu:20260417` image as `ubuntu` (UID 1000). It checks the GPU on
creation. In the container terminal, run

```bash
python demo.py
python -m unittest -v
python train.py --device cuda --size 15m --steps 10 --batch 4
```

The demo is a CPU example. The last command requires CUDA and prints the
device and parameter count before training. Files saved under `checkpoints/`
stay in the project on the host. The `bash run_cpu.sh` examples below are
for a host terminal. Inside the dev container, replace `bash run_cpu.sh`
with `python`.

This setup uses Docker's experimental image mount, tested with Docker
29.1.3. Keep both local images. The mount source `7b324d212a44` identifies
`pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime`. Only its `/opt/conda`
directory is mounted, read-only. VS Code uses `/opt/conda/bin/python`
for PyTorch. The original TensorFlow interpreter remains at `/usr/bin/python`.

## 1. See one update

From this directory, the local Docker image already contains CPU PyTorch.
The wrapper runs Python offline and mounts the project read-only.

```bash
bash run_cpu.sh demo.py
bash run_cpu.sh demo.py --momentum 0.9
bash run_cpu.sh -m unittest -v
```

With PyTorch installed directly, replace `bash run_cpu.sh` with `python3`.
To set up a separate environment for GPU training, use a CUDA-enabled PyTorch
build compatible with your driver and RTX 5090. See the [PyTorch installer](https://pytorch.org/get-started/locally/).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
python demo.py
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

Open `optimizers.py` and follow `param -= lr * direction`.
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
bash run_cpu.sh train.py --optimizer sgd --lr 0.03
bash run_cpu.sh train.py --optimizer momentum --lr 0.03
bash run_cpu.sh train.py --optimizer adamw
bash run_cpu.sh train.py --size 15m --steps 2 --batch 1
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
you can run a short GPU check in the dev container or your virtual environment.

```bash
python train.py --device cuda --size 15m --steps 10 --batch 4
python train.py --device cuda --size 15m --text data/local/suomi.txt \
    --prompt "Koira" --steps 1000 --batch 16 --save checkpoints/first.pt
```

Only the second command requires your own text file. Saving is opt-in and
refuses to overwrite a checkpoint. Without `--save`, training ends after
printing a sample. The Docker wrapper is for read-only CPU experiments.
