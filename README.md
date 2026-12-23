# cyber-ai-distill

Build a small cybersecurity language model in one notebook: distil a larger teacher's knowledge into a small student, fine-tune it on defensive security Q&A, then refine it with **on-policy distillation**, the recipe Qwen used to build its own small Qwen3 models.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/madhav921/cyber-ai-distill/blob/main/distill.ipynb)

```
Stage 1  ATT&CK text ─► teacher + student read the same text ─► student matches teacher's next-token distribution
Stage 2  Fenrir Q&A  ─► student learns reference answers + teacher's distribution on each answer token
Stage 3  questions   ─► student writes answers ─► teacher scores every token ─► student fixes its own mistakes
Score    SecQA, CTIBench, CyberMetric (dev picks the best stage, test is reported) + perplexity + teacher agreement
```

## Research direction

This notebook is **v0**: a general security Q&A student, kept as a working baseline. The project's goal is a small model or agent that beats large general LLMs on a narrow, verifiable security task, starting with **code review for vulnerabilities**. Under that goal, ATT&CK and Fenrir are the wrong training data.

| Document | What it holds |
|---|---|
| [docs/RESEARCH_REPORT.md](docs/RESEARCH_REPORT.md) | Research report for review: basics (small models, distillation, losses and settings), prior work, how the method was chosen, the reason for each pipeline choice, open doubts and next steps |
| [docs/KNOWLEDGE_BASE.md](docs/KNOWLEDGE_BASE.md) | Structured literature review: small security models, vulnerability-detection systems, agents, methods, datasets, benchmarks, failure modes, model choices, gaps, legal notes, with links |
| [docs/STRATEGY_CODE_REVIEW_MODEL.md](docs/STRATEGY_CODE_REVIEW_MODEL.md) | Revised (v2) plan for the code-review model, with errata against v1 |
| [docs/archive/model-specialization-research-v1.md](docs/archive/model-specialization-research-v1.md) | Original strategy document, unchanged |

## Quick start

**Colab:** click the badge → *Runtime → Change runtime type → T4 GPU* → *Run all*. If an import error appears right after the install cell: *Runtime → Restart session*, then *Run all* again.

**Local:**
```bash
git clone https://github.com/madhav921/cyber-ai-distill && cd cyber-ai-distill
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
jupyter notebook distill.ipynb
```
NVIDIA GPU: install the CUDA build of PyTorch first ([pytorch.org](https://pytorch.org/get-started/locally/)).

## Profiles

| Profile | Teacher ➜ Student | Hardware | Notes |
|---|---|---|---|
| `cpu` | SmolLM2-360M-Instruct ➜ SmolLM2-135M-Instruct | any | Proves the pipeline; too small to learn much |
| `gpu` (default on CUDA) | Qwen3-1.7B ➜ Qwen3-0.6B | 16 GB, e.g. Colab T4 | ~1M ATT&CK tokens, 4k Q&A, 800 on-policy prompts |
| `gpu-large` | Qwen3-8B ➜ Qwen3-1.7B | 40 GB+, e.g. A100 | 5M tokens, 20k Q&A, 3k prompts |
| `gpu-security` | Foundation-Sec-8B-Instruct ➜ Llama-3.2-1B-Instruct | 40 GB+ | Security-trained teacher; accept Meta's Llama 3.2 licence and log in first |

Run time on a T4 for `gpu` is an estimate of 1.5–3 hours; it has not been measured.

## Why these models

| Choice | Reason |
|---|---|
| **Qwen3 for GPU profiles** | Qwen3's own small models (0.6B–14B) were built by strong-to-weak distillation: off-policy first, then on-policy ([Qwen3 report](https://arxiv.org/abs/2505.09388)). This notebook runs the same recipe, on security data. Apache-2.0, one tokenizer across all sizes, plain transformer architecture |
| **1.7B ➜ 0.6B on a T4** | A T4 has no native bf16, so the teacher runs in fp16. If fp16 overflows, the notebook reloads the teacher in fp32: 1.7B fits that way (~7 GB), a 4B teacher would not |
| **8B ➜ 1.7B on 40 GB+** | Bigger, stronger teacher; ~4.7× size gap, same family and post-training lineage |
| **Foundation-Sec-8B-Instruct teacher** | The only open security-specialised teacher whose tokenizer is shared by a small student. Its base was continued-pretrained on 8B tokens of security data ([report](https://arxiv.org/abs/2601.21051)). Not the default: it needs 40 GB+ and Meta's licence for the Llama 3.2 student |
| **SmolLM2 for CPU** | Smallest modern instruct pair with a shared tokenizer; Apache-2.0 |
| **Instruct models, not base** | The end product must answer questions; stages 2–3 use the chat template |
| **Not Qwen3.5** | Newer and stronger at small sizes, but its small models are multimodal (image-text-to-text) with a hybrid Gated DeltaNet architecture that needs the newest libraries and kernels. Untested here; set it via `OVERRIDES` if you want to try |
| **Not GPT-4 / Claude as teacher** | Logit distillation needs the teacher's full next-token distribution, which hosted APIs don't expose |
| **Not BERT** | It can't generate text, so it can't answer questions or be distilled this way. For classifiers (phishing, log triage), a separate pipeline fits better |

**Tokenizer check:** teacher and student must assign the same ids to every regular token; chat-control tokens may differ (e.g. Llama 3.1 vs 3.2). The notebook stops with a clear error otherwise.

## Why this pipeline

| Choice | Reason |
|---|---|
| **3 stages, in this order** | Stage 1 adds domain knowledge, stage 2 teaches the answer format, stage 3 needs a student that already answers sensibly so the teacher's per-token scores are informative. Qwen3 and [Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/) both run on-policy distillation after an off-policy phase |
| **Stage 1: forward KL + CE, 0.5 / 0.5** | KL transfers the teacher's modelling of security text; CE teaches the facts in ATT&CK that a general teacher may not know |
| **Temperature 1** | Trains on the teacher's actual distribution. Hinton's T > 1 helps classifiers with few classes; over a 150k-token vocabulary it inflates the long tail. Configurable |
| **Stage 2: CE + KL on answer tokens only** | The reference answer carries domain content; the teacher's distribution adds "dark knowledge" about plausible alternatives. The teacher is loaded anyway for stage 3 |
| **Stage 3: reverse KL on student samples** | Training on fixed text never shows the student its own errors (exposure bias). On-policy distillation scores the states the student actually reaches ([GKD](https://arxiv.org/abs/2306.13649)). Reverse KL is mode-seeking: a small student commits to the teacher's main answer instead of spreading probability over everything ([MiniLLM](https://arxiv.org/abs/2306.08543)); [CT0](https://arxiv.org/abs/2610.16550) uses the same objective for a security model |
| **Exact reverse KL over the full vocabulary** | The teacher runs locally, so all its probabilities are available. That is lower variance than the single-sample estimate APIs force |
| **Sampling at temperature 1, no top-k / top-p** | The training states must come from the student's real distribution |
| **Orca-style system messages on half the stage-3 prompts** | Orca transferred explanation traces, not just answers ([Orca](https://arxiv.org/abs/2306.02707)). Here the teacher scores the student's answer under "explain step by step" instructions, so its explanatory behaviour transfers through logits, not copied text |
| **Qwen3 non-thinking mode** | Thinking traces run to thousands of tokens; too costly for on-policy sampling on a T4 |
| **LoRA, merged after each stage** | Cheap and stable; each stage starts from the previous one's weights |
| **LoRA on all attention and MLP layers, not `lm_head`** | All-layer adapters work markedly better than attention-only ([QLoRA](https://arxiv.org/abs/2305.14314)); `lm_head` is huge |
| **LoRA rank 8 / 16 / 32, alpha = 2 × rank** | More capacity for bigger students; alpha = 2r is the common default |
| **Learning rates: stage 3 is 4–5× lower** | On-policy updates feed back into the next samples; smaller steps keep training stable |
| **Student fp32, teacher half precision, mixed precision on CUDA** | Accurate small LoRA updates; the teacher only does inference |
| **bf16 only on compute capability 8.0+** | A T4 reports bf16 support through slow emulation; it gets fp16 instead |
| **Loss scaled per token; Trainer told it is a mean** | Otherwise recent transformers versions skip dividing by gradient-accumulation steps |
| **Gradient clipping at 1.0** | Guards against spikes, especially in stage 3 |

## Data

| Role | Source | Licence | Why |
|---|---|---|---|
| Stage 1 | [MITRE ATT&CK Enterprise](https://github.com/mitre-attack/attack-stix-data) (~4,800 documents) | ATT&CK Terms of Use | Expert-curated adversary behaviour; no login; always current |
| Stage 2 + 3 | [Fenrir v2.0](https://huggingface.co/datasets/AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.0) (~100k Q&A) | Apache-2.0 | Defensive focus, includes refusals; permissive |
| Optional | [Primus-Reasoning](https://huggingface.co/datasets/trendmicro-ailab/Primus-Reasoning) | ODC-By, gated | o1 / DeepSeek-R1 reasoning traces. Generated on CTIBench tasks, so CTIBench scoring is switched off when it is used |
| Optional | [Primus-FineWeb](https://huggingface.co/datasets/trendmicro-ailab/Primus-FineWeb) | ODC-By, gated | Billions of tokens of security web text for stage 1 |
| Benchmark | [SecQA](https://huggingface.co/datasets/zefang-liu/secqa) v1 + v2 | CC BY-NC-SA 4.0 | Security exam questions, two difficulty levels |
| Benchmark | [CTIBench-MCQ](https://huggingface.co/datasets/AI4Sec/cti-bench) | CC BY-NC-SA 4.0 | Threat-intelligence questions; used by Foundation-Sec, Primus and CyberPal, so results are comparable |
| Benchmark | [CyberMetric-500](https://github.com/cybermetric/CyberMetric) | see repo | Broad security knowledge |

The non-commercial benchmarks are only scored, never trained on. Add your own text with `EXTRA_TEXT_FILES`, your own Q&A with `SFT_FILE`.

**ATT&CK into text:** one document per technique, group, malware, tool, mitigation, campaign, data source and detection, plus one per entity listing its documented behaviours. Revoked and deprecated objects are dropped; citations and links are stripped.

## Evaluation rigour

| Choice | Reason |
|---|---|
| **Decontamination** | Training text sharing any 8-word sequence with a benchmark question is dropped (GPT-3 used 13; many questions are shorter) |
| **Dev / test split (30 / 70)** | The best stage is chosen on dev and reported on test, so the choice never sees test answers |
| **Best stage kept, not the last** | If a stage hurts, the earlier model ships |
| **Answer scored by the most likely letter** | No free-text parsing; robust for small models. It also limits the "educator effect", where explanation-trained models ignore "answer with a letter" ([Kilic et al., 2026](https://aclanthology.org/2026.nlpaics-1.6/)) |
| **Three benchmarks** | One small benchmark is noisy |
| **Perplexity and teacher agreement** | Show whether knowledge and imitation moved, even when accuracy is flat |
| **Reload check** | The saved model must reproduce the measured perplexity |

**Reading results:** 25 % is random guessing. Small students often start near it; watch the change across stages. Stage 2 can raise ATT&CK perplexity slightly as the model shifts towards answering.

## Outputs (`kd-output/`)

| Path | Contents |
|---|---|
| `stage-1-domain-kd/`, `stage-2-sft-kd/`, `stage-3-on-policy-kd/` | Student after each stage |
| `final-model/` | The stage with the best dev score; load with `AutoModelForCausalLM.from_pretrained` |
| `metrics.json` | Settings, all scores, sample answers, chosen stage |

## How this relates to existing work

| Work | Method | Relation |
|---|---|---|
| [Alpaca](https://crfm.stanford.edu/2023/03/13/alpaca.html) (2023) | Fine-tune on 52k answers written by text-davinci-003 | Text-level distillation; like stage 2 with teacher-written data |
| [Orca](https://arxiv.org/abs/2306.02707) (2023) | Fine-tune on GPT-4 explanation traces | Stage 3 borrows its system messages, but transfers through logits |
| [Llama-Primus-Reasoning](https://huggingface.co/trendmicro-ailab/Llama-Primus-Reasoning) (Trend Micro, 2025) | Security pretraining + o1 reasoning traces | Its data is an option here |
| [CyberPal 2.0](https://arxiv.org/abs/2510.14113) (IBM, 2025) | SFT on chain-of-thought data from gpt-oss-120b, 4B–20B | Orca-style, no logits |
| [Foundation-Sec-8B-Reasoning](https://arxiv.org/abs/2601.21051) (Cisco, 2026) | Security pretraining, SFT, then RL with verifiable rewards | Its instruct sibling is the `gpu-security` teacher |
| [CT0 / alias3-micro](https://arxiv.org/abs/2610.16550) (Alias Robotics, 2026) | On-policy reverse-KL distillation into Qwen3.5-4B | Closest to stage 3 |
| [Qwen3](https://arxiv.org/abs/2505.09388) (2025) | Off-policy then on-policy distillation into small models | The recipe this notebook follows |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Teacher and student tokenizers differ` | Pick both from the same model family |
| `non-finite loss` | `PRECISION = "fp32"`, or `"bf16"` on A100 / L4 / H100 |
| CUDA out of memory | `OVERRIDES = {"block_size": 256, "sft_max_len": 512, "opd_max_new": 192}` or `"grad_ckpt": True` |
| Gated dataset or model won't download | Accept its terms on Hugging Face, then `from huggingface_hub import login; login()` |
| No internet on the training machine | Set `teacher` / `student` to local folders, `SFT_FILE` to local Q&A, and copy `enterprise-attack.json` and `CyberMetric-500-v1.json` into `data/` |
| Stage 3 is slow | Lower `opd_prompts` or `opd_max_new`; generation dominates its time |

## Responsible use

Security fine-tuning can weaken a model's refusals of harmful requests. Fenrir includes refusals, but test the final model's behaviour before deploying it.

## Tested

Run end to end on CPU with transformers 4.51 and 5.27 and peft 0.13 and 0.22, using small local teacher/student pairs with the real Qwen3 and Llama 3.2 chat templates and a GPT-2 pair without one. The real ATT&CK and CyberMetric downloads were used; Fenrir, SecQA and CTIBench were replaced by stand-ins with their real columns. Checked separately:
- The reverse-KL value matches a manual calculation, and LoRA lowers it during training.
- Decontamination catches a planted overlap.
- Mismatched tokenizers stop with the intended error.
- The saved model reloads with identical perplexity.

**Not yet run:** the real models, the Hugging Face dataset downloads, and the GPU paths (fp16 fallback, gradient scaling, bf16). So real accuracy gains and run times are unknown until the notebook runs on a GPU.
