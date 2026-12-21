# cyber-ai-distill

Build a small cybersecurity language model in one notebook: **distil** a large teacher's threat knowledge into a small student, then **fine-tune** the student on defensive security Q&A, and **measure** every stage on security benchmarks.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/madhav921/cyber-ai-distill/blob/main/distill.ipynb)

```
MITRE ATT&CK text ──► teacher ──► next-token probabilities ─┐
                  └─► student (LoRA) ◄── match them ────────┘   Stage 1: distil
Fenrir security Q&A ─► distilled student (new LoRA) ─► learn answers   Stage 2: fine-tune
SecQA + CyberMetric + perplexity ─► scored before, after stage 1, after stage 2
```

## Quick start

**Colab:** click the badge → *Runtime → Change runtime type → T4 GPU* → *Run all*.
If an import error appears right after the install cell: *Runtime → Restart session*, then *Run all* again.

**Local:**
```bash
git clone https://github.com/madhav921/cyber-ai-distill && cd cyber-ai-distill
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
jupyter notebook distill.ipynb
```
NVIDIA GPU: install the CUDA build of PyTorch first ([pytorch.org](https://pytorch.org/get-started/locally/)). Apple Silicon and plain CPU work as is.

## Notebook steps

| Step | What happens |
|---|---|
| 1 | Install packages; detect CUDA / Apple MPS / CPU and bf16 / fp16 support |
| 2 | Settings (the only cell you normally edit) |
| 3 | Load frozen teacher + student; check they share a tokenizer |
| 4 | Download and build data: ATT&CK text, Fenrir Q&A, SecQA, CyberMetric |
| 5 | Define the loss and a trainer that runs the teacher on every batch |
| 6 | Score teacher and original student |
| 7 | **Stage 1** distillation → merge → score |
| 8 | **Stage 2** fine-tuning → merge → score |
| 9 | Side-by-side answers to security questions from every stage |
| 10 | Save the final model, reload it from disk, check it matches |

## Profiles

| Profile | Teacher ➜ Student | Hardware | Distil text | Fine-tune pairs | Benchmark questions |
|---|---|---|---|---|---|
| `cpu` | SmolLM2-360M-Instruct ➜ SmolLM2-135M-Instruct | any (a slow demo) | 40k tokens | 300 | 100 per benchmark |
| `gpu` | Qwen2.5-1.5B-Instruct ➜ Qwen2.5-0.5B-Instruct | 16 GB, e.g. Colab T4 | ~1M tokens (all of ATT&CK) | 4,000 | all |
| `gpu-large` | Qwen2.5-7B-Instruct ➜ Qwen2.5-1.5B-Instruct | 40 GB+, e.g. A100 | all of ATT&CK × 2 epochs | 20,000 | all |

`PROFILE = "auto"` picks `gpu` with CUDA, else `cpu`. Run time depends heavily on hardware; the `gpu` profile should take well under an hour on a T4 (estimate, not yet measured).

## Data

| Role | Source | Size | Licence | Why |
|---|---|---|---|---|
| Distillation text | [MITRE ATT&CK Enterprise](https://github.com/mitre-attack/attack-stix-data) (STIX, from GitHub) | ~4,800 documents, ~4M characters | MITRE ATT&CK Terms of Use (free, with attribution) | The industry-standard, expert-curated knowledge base of adversary behaviour; no login; always current |
| Fine-tuning | [Fenrir v2.0](https://huggingface.co/datasets/AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.0) | ~100k Q&A pairs | Apache-2.0 | Defensive focus (OWASP, ATT&CK, NIST CSF, cloud, crypto), includes refusals of malicious requests; no login; permissive licence |
| Benchmark | [SecQA](https://huggingface.co/datasets/zefang-liu/secqa) v1 + v2 test | small | CC BY-NC-SA 4.0 (evaluation only) | Published 4-option security exam, two difficulty levels |
| Benchmark | [CyberMetric-500](https://github.com/cybermetric/CyberMetric) | 500 questions | see repo | Widely reported security knowledge benchmark (e.g. by Primus, CyberLLMInstruct) |

**How ATT&CK becomes text:** one document per technique, group, malware, tool, mitigation, campaign, data source and detection analytic (ID, name, aliases, tactics, platforms, description, detection notes), plus one document per entity listing its documented behaviours from ATT&CK relationships. Revoked and deprecated objects are dropped; citation markers and markdown links are stripped.

**Add more sources** in Step 2:
* `EXTRA_TEXT_FILES = ["my_reports.txt"]`: your own incident reports, threat intel, policies (paragraphs split on blank lines).
* `HF_TEXT_DATASET = ("trendmicro-ailab/Primus-FineWeb", None, 20_000)`: ~2.5B tokens of security web text (ODC-By, gated: accept its terms on Hugging Face and log in with `huggingface_hub.login()` first).
* `SFT_FILE = "pairs.jsonl"`: your own Q&A with `user`, `assistant` (and optional `system`) fields.

## Why each choice

**Models**
| Choice | Reason |
|---|---|
| Instruct models, not base | The end product must answer questions; stage 2 uses the chat template |
| Teacher and student from the same family | The loss compares probabilities token by token, so the vocabularies must be identical. Step 3 enforces this |
| Qwen2.5 for GPU | Strong knowledge for its size, Apache-2.0, sizes 0.5B / 1.5B / 7B share one tokenizer, 3× teacher/student ratio fits a 16 GB T4 |
| SmolLM2 for CPU | Smallest modern instruct pair with a shared tokenizer (135M / 360M), Apache-2.0 |
| No security-specialised teacher by default | Open ones (e.g. Foundation-Sec-8B, Llama-Primus) are 8B Llama-3 models: too big for a T4 and need a Llama-3-tokenizer student. Set them via `OVERRIDES` on a large GPU; Step 3 checks compatibility |

**Pipeline**
| Choice | Reason |
|---|---|
| Distil first, then fine-tune | Distillation adds domain knowledge from the teacher; fine-tuning then teaches the answer style on top of it. Reversed, distillation on raw text would erode the Q&A behaviour |
| Merge LoRA after each stage | Stage 2 starts from the distilled weights; the final model is a single standard model |
| Fresh LoRA for stage 2 | Each stage's change stays separate; `stage2-lora/` can be shared alone |
| Teacher freed in stage 2 (`SFT_BETA = 0`) | Fine-tuning learns from real answers; freeing the teacher saves memory. Set `SFT_BETA > 0` to keep it as a guide |
| Shuffled documents, 5 % held out | Validation text is never trained on; the order of ATT&CK's file does not bias training |

**Loss**
| Choice | Reason |
|---|---|
| `0.2 × CE + 0.8 × KL` | KL carries the teacher's knowledge, including its 2nd and 3rd choices; CE keeps the student anchored to the real text |
| Temperature 2, KL × T² | Softens both distributions so less likely tokens teach something; T² keeps gradient size comparable (Hinton et al.) |
| Labels shifted by one | Output at position *i* predicts token *i + 1* |
| Per-token mean over target tokens | Loss scale does not depend on batch or sequence length; padding never counts |
| Fine-tuning: loss on answer tokens only | The model learns to answer, not to repeat questions |
| Fenrir system prompt off (`SFT_USE_SYSTEM`) | It is a long policy text repeated in every row; it costs context and teaches nothing new |
| Trainer told the loss is already a mean | Recent transformers versions otherwise skip dividing by gradient-accumulation steps, inflating gradients |

**LoRA and training**
| Choice | Reason |
|---|---|
| LoRA on all attention and MLP layers, not `lm_head` | Adapting every block works markedly better than attention-only (QLoRA paper); `lm_head` is huge and adds little |
| Rank 8 / 16 / 32 by profile, alpha = 2 × rank | Bigger students can use more capacity; alpha = 2r is the common default |
| Learning rate 3e-4 / 2e-4 / 1e-4 | Standard LoRA range; lower for bigger models |
| Cosine schedule, 5 % warmup | Stable start, smooth finish |
| Student float32, teacher half precision, mixed precision on CUDA | Small LoRA updates stay accurate; the teacher only does inference |
| Gradient checkpointing only on `gpu-large` | Saves memory where it is needed; costs ~30 % speed |
| Eval loss only (`prediction_loss_only`) | Never stores full-vocabulary logits (150k columns for Qwen) during evaluation |

**Evaluation**
| Choice | Reason |
|---|---|
| Multiple choice scored by the most likely answer letter | Works even for small models that do not follow answer formats; no parsing of free text |
| Two benchmarks | One small benchmark is noisy; agreement between two is more convincing |
| Perplexity from cross-entropy only | The combined training loss is not a perplexity |
| Teacher agreement | Directly shows the student imitating the teacher |
| Reload check on the saved model | Proves the file on disk is what was measured |

## Outputs (`kd-output/`)

| Path | Contents |
|---|---|
| `stage1-distilled/` | Student after distillation (full model) |
| `stage2-lora/` | The fine-tuning adapter alone (small) |
| `final-model/` | Final model; load with `AutoModelForCausalLM.from_pretrained` |
| `metrics.json` | Settings, every score at every stage, sample answers |

## Reading the results

| Metric | Good direction | Note |
|---|---|---|
| SecQA, CyberMetric | Up | 25 % = random guessing. Small students often sit near it; watch the change, not the level |
| ATT&CK ppl | Down after stage 1 | Knowledge absorbed from the teacher |
| teacher agreement | Up after stage 1 | Imitation of the teacher |
| answer ppl | Down after stage 2 | Fine-tuning working |

Fine-tuning can nudge ATT&CK perplexity back up slightly; that is normal as the model shifts toward answering. Scores move more with the `gpu` profiles, more data and more epochs.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Teacher and student tokenizers differ` | Use models from the same family |
| CUDA out of memory | `OVERRIDES = {"block_size": 256, "sft_max_len": 512}`, or `"grad_ckpt": True` |
| Download fails on a gated dataset or model | Accept its terms on Hugging Face, then `from huggingface_hub import login; login()` |
| No internet on the training machine | Download models elsewhere; set `teacher` / `student` to local folders, `SFT_FILE` and `EXTRA_TEXT_FILES` to local data, and copy `enterprise-attack.json` and `CyberMetric-500-v1.json` into `data/` |
| Too slow | You are on CPU; switch Colab to a GPU or lower the profile's token and example counts |

## Fixes compared with the notebook this started from

Replaces [AIAnytime/Knowledge-Distillation-Notebook](https://github.com/AIAnytime/Knowledge-Distillation-Notebook):

| Problem | Effect | Fix |
|---|---|---|
| Labels not shifted | Trained to predict the current token | Output *i* vs token *i + 1* |
| KL `batchmean` on 3-D logits | KL summed over positions, swamped CE (loss ≈ 962) | Per-token mean |
| Perplexity from combined loss | Reported ≈ 1e39 | Cross-entropy only |
| LoRA missed GPT-2 `Conv1D` | Only `lm_head` trained | `all-linear` + `fan_in_fan_out` |
| Mistral teacher with TinyLlama student | Different vocabularies; KL step fails | Same family + explicit check |
| Gradient accumulation not divided | Gradients 8–16× too large | Fixed in the trainer |
| Eval/save every 200 of 49 steps | Never evaluated | Steps from run length |
| 8-bit teacher (bitsandbytes) | Fails on CPU / Apple / some GPUs | Half precision on GPU, fp32 elsewhere |
| Generic Wikipedia text, no domain eval | Nothing security-specific | ATT&CK, Fenrir, SecQA, CyberMetric |

## Responsible use

Fine-tuning on security data can weaken a model's refusal of harmful requests (CyberLLMInstruct, 2025). This project uses a defensive dataset that includes refusals, but test the final model's behaviour before deploying it.

## Tested

End to end on CPU with transformers 4.46 and 5.27, peft 0.13 and 0.22, using small local teacher/student pairs (Qwen2-style with a chat template, GPT-2-style without), the real ATT&CK and CyberMetric downloads, and stand-ins for Fenrir and SecQA in their real column formats. Covered: both stages, each stage alone, teacher kept in stage 2, gradient checkpointing, your-own-text input, saving, merging, reloading and the usage snippet. Not yet run: the real SmolLM2 / Qwen models, the Hugging Face downloads of Fenrir and SecQA, and the CUDA mixed-precision path.
