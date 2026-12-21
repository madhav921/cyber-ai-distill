# cyber-ai-distill

Knowledge distillation for causal language models in one notebook: a large **teacher** model teaches a smaller **student** by sharing its next-token probabilities, and only small **LoRA** adapters in the student are trained.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/madhav921/cyber-ai-distill/blob/main/distill.ipynb)

| File | Purpose |
|---|---|
| `distill.ipynb` | The full pipeline, step by step |
| `requirements.txt` | Packages for running locally |

## Quick start

**Google Colab (recommended)**

1. Click the badge above.
2. *Runtime → Change runtime type → T4 GPU* (or any GPU). Without a GPU it still runs, using the small CPU profile.
3. *Runtime → Run all*.

If Colab shows an import error right after the install cell, use *Runtime → Restart session* and run all again. This happens only when the install upgraded a package that was already loaded.

**Local machine**

```bash
git clone https://github.com/madhav921/cyber-ai-distill
cd cyber-ai-distill
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
jupyter notebook distill.ipynb
```

For an NVIDIA GPU, install the CUDA build of PyTorch first by following [pytorch.org](https://pytorch.org/get-started/locally/). Apple Silicon (MPS) and plain CPU work with the default install.

## What the notebook does

| Step | What happens |
|---|---|
| 1 | Installs packages and detects CUDA, Apple MPS or CPU, plus bf16/fp16 support |
| 2 | Settings: models, data, loss weights, LoRA size |
| 3 | Loads a frozen teacher and the student, and checks they share a tokenizer |
| 4 | Attaches LoRA adapters to every attention and MLP layer of the student |
| 5 | Tokenises text and cuts it into fixed-length blocks |
| 6 | Defines the distillation loss and a Trainer that runs the teacher on every batch |
| 7 | Measures teacher and student before training |
| 8 | Trains |
| 9 | Measures again and prints sample generations from teacher, student before and student after |
| 10 | Saves the adapter and a merged model, reloads the merged model from disk and checks it matches |

## Settings

Everything you normally change is in **Step 2**.

| Profile | Teacher ➜ Student | Default data | Runs on |
|---|---|---|---|
| `cpu` | GPT-2 (124M) ➜ DistilGPT-2 (82M) | 60k tokens of WikiText-2 | Any machine, minutes |
| `gpu` | Qwen2.5-1.5B ➜ Qwen2.5-0.5B | 500k tokens of WikiText-2 | 16 GB GPU such as a Colab T4 |

`PROFILE = "auto"` uses `gpu` when CUDA is available, otherwise `cpu`.

* **Your own data**: set `TEXT_FILE = "path/to/file.txt"` (UTF-8, at least 10 non-empty lines). 90 % of the lines train and 10 % validate. Domain text such as incident reports or threat-intel write-ups goes here.
* **More training**: `OVERRIDES = {"train_tokens": 2_000_000, "epochs": 2}`. Any profile key can be overridden this way.
* **Other models**: set `teacher` and `student` in a profile or in `OVERRIDES`. Local folders work too. They **must use the same tokenizer** (same model family), because the loss compares the two models token by token. Step 3 stops with a clear message if they don't.
* **Loss weights**: `ALPHA` (real next token), `BETA` (match the teacher), `TEMPERATURE` (how much the teacher's less likely tokens count).

## Outputs

Written to `kd-output/`:

| Path | Contents |
|---|---|
| `lora-adapter/` | Only the trained adapters, a few MB. Load on top of the original student with `PeftModel.from_pretrained`. |
| `merged/` | Student with adapters folded in. Load with `AutoModelForCausalLM.from_pretrained("kd-output/merged")`. |
| `metrics.json` | Settings and all before/after measurements |

## Reading the results

| Metric | Meaning | Good direction |
|---|---|---|
| Perplexity | How surprised the model is by real validation text (from cross-entropy only) | Down |
| Teacher agreement | Share of positions where the student's top next token equals the teacher's | Up |

The training log's `eval_loss` is the combined distillation loss, not a perplexity.

The `cpu` profile is a demonstration. DistilGPT-2 was itself distilled from GPT-2 and the run is short, so expect small changes. The `gpu` profile, more tokens or your own domain text give larger gains.

## How it works

For each block of text, both models produce, at every position, a score for every token in the vocabulary. The output at position *i* predicts token *i + 1*, so outputs are compared with the labels shifted one place.

```
loss = ALPHA × cross_entropy(student, real next token)
     + BETA  × KL(teacher ‖ student) at TEMPERATURE × TEMPERATURE²
```

* **Cross-entropy** asks: did the student give high probability to the token that actually comes next?
* **KL divergence** asks: does the student's whole distribution look like the teacher's? Dividing logits by the temperature softens both distributions so that the teacher's second and third choices also teach something. Multiplying by temperature² keeps gradients at a comparable scale.

Both terms are averaged per real token, ignoring padding.

**LoRA** freezes the student's original weights and learns a small correction `B·A` for each attention and MLP projection. This makes training cheap and the saved adapter tiny. The loss decides *what the student learns from*; LoRA decides *which weights may change*.

## Fixes compared with the notebook this started from

This replaces [AIAnytime/Knowledge-Distillation-Notebook](https://github.com/AIAnytime/Knowledge-Distillation-Notebook), which had these problems:

| Problem in the original | Effect | Fix here |
|---|---|---|
| Labels not shifted | Student was trained to predict the current token, not the next | Compare output *i* with token *i + 1* |
| KL `batchmean` on 3-D logits | Summed over every position, so KL swamped cross-entropy (training loss ≈ 962) | Flatten to `(tokens, vocab)` so it is a per-token mean |
| Perplexity from the combined loss | Reported perplexity ≈ 1e39, meaningless | Perplexity from cross-entropy only |
| LoRA target detection missed GPT-2's `Conv1D` | Adapters landed only on `lm_head`; the transformer body never learned | `target_modules="all-linear"` with `fan_in_fan_out` for `Conv1D` |
| Large profile paired Mistral with TinyLlama | Different vocabularies, so the KL step would fail | Same-family pair, plus an explicit tokenizer check |
| Trainer skips loss scaling with gradient accumulation in recent versions | Gradients `grad_accum` times too large | Trainer told the loss is already a mean |
| Eval and save every 200 steps in a 49-step run | Never evaluated or saved during training | Steps derived from run length, model saved explicitly |
| 8-bit teacher via bitsandbytes | Fails on CPU, Apple Silicon and some CUDA setups | Teacher in fp16/bf16 on GPU, fp32 elsewhere |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Teacher and student tokenizers differ` | Pick both models from the same family, e.g. Qwen2.5-7B ➜ Qwen2.5-0.5B or Llama-3.2-3B ➜ Llama-3.2-1B |
| CUDA out of memory | `OVERRIDES = {"block_size": 256}` first, then a smaller teacher |
| `Not enough text for one block` | Lower `block_size` or add text |
| Gated model (e.g. Llama) won't download | Accept its licence on Hugging Face and log in with `from huggingface_hub import login; login()` |
| No internet on the training machine | Download the models elsewhere and set `teacher` / `student` to local folders, with `TEXT_FILE` for data |
| Very slow | You're on CPU; that's expected for anything beyond the `cpu` profile |

## Tested

End to end on CPU with transformers 4.46 and 5.27, peft 0.13 and 0.22, using small offline GPT-2 and Qwen2 model pairs (including mismatched padded vocabularies). This covers loading, LoRA placement, the loss, training, evaluation, saving, merging and reloading. The CUDA mixed-precision path and the full-size `gpu` profile have not yet been run.
