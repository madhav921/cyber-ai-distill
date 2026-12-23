# Small cybersecurity language model: research and method

Madhav · 23 December 2026

## 1. Summary

We want a small, privately hosted cybersecurity model that beats large general models on one narrow security task. The research points to one method: **distil from a larger open model, keep only teacher answers that match the ground truth, then let the student improve on its own outputs.**

| Question | Answer |
| --- | --- |
| What are we building? | A language model under 10 billion parameters, specialised for security, running on one GPU |
| Which method? | White-box distillation in stages: learn from fixed text first, then on-policy refinement |
| Which first task? | Code review for vulnerabilities: verdict, weakness type (CWE), location, explanation, fix |
| What exists today? | A complete three-stage distillation notebook (v0) on general security Q&A, plus a literature review and a code-review plan |
| What results do we have? | **None on real models yet.** The notebook ran end to end only with small stand-in models on a CPU |

Three points to state openly:

- **v0 proves the training method, not the final goal.** Its data is general security knowledge, not code review.
- **“A small security model beats large ones” is already published** ([CyberPal 2.0](https://arxiv.org/abs/2510.14113), [R2Vul](https://arxiv.org/abs/2504.04699)). Our contribution has to be narrower than that.
- **The loss weights and temperature are starting values.** We have not tuned them.

Material: [repository](https://github.com/madhav921/cyber-ai-distill) · [notebook](../distill.ipynb) · [literature review](KNOWLEDGE_BASE.md) · [code-review plan](STRATEGY_CODE_REVIEW_MODEL.md)

## 2. Basics

### 2.1 Small language model

There is no fixed size cut-off. [Belcak et al. (NVIDIA, 2025)](https://arxiv.org/abs/2506.02153) define a small language model by use: it runs on ordinary hardware fast enough for one user’s agent. In practice that means **under about 10 billion parameters**.

Why small models suit a security agent:

- **Cost:** the same paper puts serving a 7B model at 10–30× cheaper than a 70–175B model.
- **Privacy:** code and logs stay on our own GPU; nothing goes to an outside API.
- **Fast updates:** LoRA fine-tuning takes GPU-hours, not weeks.
- **Narrow tasks:** an agent repeats a few fixed jobs, so a model trained on just those can match a general model there.

The cost: a small model holds less knowledge and reasons less well outside its training. That is why the task must stay narrow.

### 2.2 Knowledge distillation

Distillation trains a small **student** to copy a large **teacher**. [Hinton et al. (2015)](https://arxiv.org/abs/1503.02531) showed the teacher’s full probability spread carries more information than the single right answer. Example: for “the attacker moved \_\_\_ to the domain controller”, a teacher may give *laterally* 60% and *credentials* 30%. That second answer tells the student how the ideas relate. Hinton called this “dark knowledge”.

| Kind | What the student learns from | Needs | Examples |
| --- | --- | --- | --- |
| White-box (logit) | Teacher’s probability for every possible next token | Open teacher weights and the **same tokenizer** | Hinton 2015, MiniLLM, v0 stages 1–2 |
| Black-box (sequence-level) | Text the teacher wrote | Only the teacher’s outputs | [Alpaca](https://crfm.stanford.edu/2023/03/13/alpaca.html), [Orca](https://arxiv.org/abs/2306.02707), most security models |
| On-policy | Teacher’s scores on answers **the student itself wrote** | Open teacher (for full scores) | [GKD](https://arxiv.org/abs/2306.13649), [MiniLLM](https://arxiv.org/abs/2306.08543), Qwen3, v0 stage 3 |

Why “same tokenizer”: white-box losses compare the two models token by token. If token 4,512 means different text in each, the comparison is meaningless. v0 stops with an error if they differ.

Why we cannot use GPT or Claude as the teacher for white-box distillation: their APIs do not return the full probability list. Anthropic’s terms also forbid using Claude outputs as training targets without written permission ([support article](https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model)). So we use open-weight teachers.

### 2.3 Loss functions

Notation: p\_T is the teacher’s next-token distribution, p\_S the student’s, v a token in the vocabulary.

**Cross-entropy (CE).** Plain fine-tuning: raise the probability of the real next token y.

```latex
\mathcal{L}_{CE} = -\sum_t \log p_S(y_t \mid y_{<t}, x)
```

**Forward KL**, KL(teacher ‖ student). Penalises the student wherever the teacher puts probability and the student does not. Result: the student tries to **cover everything** the teacher considers. Called “mean-seeking”.

```latex
KL(p_T \,\|\, p_S) = \sum_v p_T(v) \log \frac{p_T(v)}{p_S(v)}
```

**Reverse KL**, KL(student ‖ teacher). Penalises the student wherever *it* puts probability and the teacher does not. Result: the student **commits to the teacher’s main answer** and drops minor ones. Called “mode-seeking”. [MiniLLM](https://arxiv.org/abs/2306.08543) argues this suits small generative students, because a small model cannot cover everything a large one knows.

```latex
KL(p_S \,\|\, p_T) = \sum_v p_S(v) \log \frac{p_S(v)}{p_T(v)}
```

**Worked example** (computed for this document). Teacher: answer A 60%, B 38%, C 2%.

| Student | Forward KL | Reverse KL | Preferred by |
| --- | --- | --- | --- |
| Spreads out: 40 / 40 / 20% | **0.18** | 0.32 | Forward KL |
| Commits: 96 / 3 / 1% | 0.70 | **0.37** | Reverse KL (relative to forward) |
| Matches exactly | 0 | 0 | Both |

Forward KL punishes the committed student heavily for nearly ignoring B. Reverse KL punishes the spread student for the 20% it puts on C, which the teacher thinks is wrong. The figure at the end of this section shows the same idea with continuous distributions.

**Other objectives we may use later**

- **Generalised JSD** ([GKD](https://arxiv.org/abs/2306.13649)): a bounded mix of the two KLs, tuned by β (0.1 behaves like forward, 0.9 like reverse).
- **Adaptive KL** ([Wu et al., 2024](https://arxiv.org/abs/2404.02657)): weights forward and reverse KL automatically.
- **ORPO** ([Hong et al., 2024](https://arxiv.org/abs/2403.07691)) and **DPO** ([Rafailov et al., 2023](https://arxiv.org/abs/2305.18290)): learn from pairs of a good and a bad answer. Covered in §4.
- **GRPO** ([DeepSeekMath, 2024](https://arxiv.org/abs/2402.03300)): reinforcement learning with checkable rewards. Covered in §4.

**Caveat on “mean-seeking vs mode-seeking”.** [Wu et al. (2024)](https://arxiv.org/abs/2404.02657) found these properties do not clearly appear in LLM distillation, and both KLs converge given enough training. [GKD](https://arxiv.org/abs/2306.13649) found the best divergence depends on the task: reverse KL won on summarisation and instruction following, forward KL did well on maths. **So the KL direction is a hypothesis to test, not a settled fact.**

### 2.4 Settings and how they affect training

The combined loss used in v0 stages 1 and 2:

```latex
\mathcal{L} = \alpha \, \mathcal{L}_{CE} + \beta \, T^2 \, KL\!\left(p_T^{(T)} \,\|\, p_S^{(T)}\right)
```

| Setting | What it does | v0 value | Raise it and… | Lower it and… |
| --- | --- | --- | --- | --- |
| α (CE weight) | Weight on the real text | 0.5 | Student learns facts in the data the teacher may not know | Student copies the teacher more closely, including its errors |
| β (KL weight) | Weight on matching the teacher | 0.5 | More transfer of the teacher’s “dark knowledge” | Closer to plain fine-tuning |
| T (temperature) | Softens both distributions before comparing | 1.0 | Minor tokens weigh more; over a \~151k-token vocabulary the long tail of junk tokens dominates | Only the top token matters; close to hard labels |
| T² factor | Keeps KL gradients the same size when T changes | applied | — | — |
| λ (student-data share, GKD) | Share of training text written by the student | 0 in stages 1–2, 1 in stage 3 | Fixes the student’s own mistakes; costs generation time | Cheaper, but student never sees its own errors |
| Sampling temperature in stage 3 | How random the student’s answers are | 1.0, no top-k / top-p | More varied states for the teacher to correct | Student trains only on its most likely answers |
| LoRA rank r | Size of the trainable adapter | 8 / 16 / 32 by profile | More capacity, more memory | Cheaper, may underfit |
| LoRA alpha | Scale of the adapter’s update | 2 × r | Larger effective step | Smaller effective step |
| Learning rate | Step size | 2e-4 (stages 1–2), 5e-5 (stage 3) on T4 profile | Faster, risk of instability | Slower, more stable |
| Gradient clipping | Caps any single update | 1.0 | — | Guards against spikes, mainly in stage 3 |

**Why T = 1 and not Hinton’s T = 2–4.** Hinton used higher T for image classifiers with a few classes, where small probabilities carry real information. A language model’s vocabulary has \~151,000 tokens. In a simple simulation for this document, a distribution with 99.97% on its top 5 tokens at T = 1 moved about 70% of its mass to the other 151k tokens at T = 2. That would train the student to match noise. T stays configurable.

**Why 0.5 / 0.5.** A neutral start, not a tuned value. It is the first thing to sweep (see §5).

Figure: forward vs reverse KL, fitting a one-peak student to a two-peak teacher (computed for this document).

![Forward vs reverse KL](img/forward-vs-reverse-kl.png)

## 3. Prior work and data

Small security models already beat much larger ones, but only on narrow tasks, and only when trained on checked data and then refined on their own outputs.

### 3.1 Small models that beat large ones

| System | Size | Task | Result | Method |
| --- | --- | --- | --- | --- |
| [R2Vul](https://arxiv.org/abs/2504.04699) (2025) | 1.5B | Find vulnerable functions, 5 languages | 81.0% macro-F1 vs 76.0% plain fine-tuning, 66.5% its 32B teacher, 69.2% Claude-Opus-4 | Teacher writes a correct and a deliberately wrong explanation; student trained with ORPO to prefer the correct one |
| [VulAgentRL](https://arxiv.org/abs/2607.26656) (2026) | 7B | Find vulnerabilities across functions, C/C++ | Pair-correct 0.378 vs 0.264 fine-tuning only, 0.273 Claude Opus 4.7, 0.066 base model | Fine-tune on teacher investigations, then GRPO with reward 0.6 verdict + 0.2 evidence + 0.2 CWE |
| [VulnLLM-R](https://arxiv.org/abs/2512.07533) (2025) | 7B | Vulnerability detection, Python / C / C++ / Java | Reported to beat static analysers and commercial reasoning models | Keep only teacher reasoning that reaches the right label |
| [CyberPal 2.0](https://arxiv.org/abs/2510.14113) (IBM, 2025) | 4B–20B | Threat intelligence | 20B beats GPT-4o, o1, o3-mini on threat-investigation tasks; 4B ranks second | Fine-tuning on expert-checked reasoning data |
| [Foundation-Sec-8B-Reasoning](https://arxiv.org/abs/2601.21051) (Cisco, 2026) | 8B | 10 security benchmarks | “Competitive with significantly larger models” | Security pre-training, fine-tuning, then RL with verifiable rewards |
| [CT0](https://arxiv.org/abs/2610.16550) (2026) | \~4B | Security agent tasks | 21.1% of Cybench subtasks vs 7.6% for its base; \~314 GPU-hours to build | Two-phase on-policy distillation |
| [Qwen3](https://arxiv.org/abs/2505.09388) (2025) | 0.6B–14B | General (maths, code, knowledge) | On-policy distillation beat RL: AIME’24 74.4% vs 67.6%, at 1,800 vs 17,920 GPU-hours | Off-policy distillation, then on-policy distillation |

The Qwen3 result is the main reason v0 uses on-policy distillation: better scores at about one tenth of the reinforcement-learning cost. [Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/) reproduced the approach and report roughly 9–30× less compute than the alternatives.

### 3.2 What the field agrees on

1. **Filter teacher output by ground truth.** Imitating a teacher copies its errors and style ([Gudibande et al., 2023](https://arxiv.org/abs/2305.15717)). Keep only teacher answers whose verdict matches the label ([From SFT to RL](https://arxiv.org/abs/2602.14012)).
2. **Refine after fine-tuning.** Preference learning, RL or on-policy distillation all beat fine-tuning alone in the table above. [From SFT to RL](https://arxiv.org/abs/2602.14012) found GRPO beat both fine-tuning and preference methods.
3. **Reward the reasoning, not only the label.** Rewarding only “vulnerable / safe” gets gamed: the model guesses right for the wrong reason ([From SFT to RL](https://arxiv.org/abs/2602.14012), [VulAgentRL](https://arxiv.org/abs/2607.26656)).
4. **Don’t over-train the first stage.** Too much fine-tuning reduces what later RL can gain ([From SFT to RL](https://arxiv.org/abs/2602.14012)).
5. **Give the model context beyond one function.** A replication of VulnLLM-R found only **29.3%** of real vulnerable/patched pairs can be judged from the function alone. On those pairs the model got both right only **17.4%** of the time, and more distillation data made it worse (14.2% with 1,307 traces vs 20.0% with 212) ([replication](https://huggingface.co/datasets/Euraika/VulnLLM-R-Interprocedural-Ceiling), author’s draft, not peer-reviewed).

### 3.3 On-policy distillation: when it works

- **Start from a fine-tuned student.** Reverse-KL on-policy training can only sharpen what the student already gives some probability to. It fails on knowledge the student has never seen ([Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/)). That is why v0 runs stages 1–2 first.
- **Teacher and student must “think” alike**, and the teacher must actually know more ([Li et al., 2026](https://arxiv.org/abs/2604.13016)). Fixes: an off-policy warm start and prompts the teacher handles well.
- **Teacher should stay within the student’s reach.** Otherwise it needs much larger batches ([Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/)).

### 3.4 Data

**Used in v0 (general security knowledge)**

| Dataset | Content | Role | Licence |
| --- | --- | --- | --- |
| [MITRE ATT&CK Enterprise](https://github.com/mitre-attack/attack-stix-data) | Adversary techniques, groups, malware, detections | Stage 1 text | ATT&CK terms of use |
| [Fenrir v2.0](https://huggingface.co/datasets/AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.0) | \~100k defensive security Q&A pairs | Stages 2–3 | Apache-2.0 |
| [Primus](https://arxiv.org/abs/2502.11191) (Trend Micro) | Security web text and reasoning traces | Optional | ODC-By, gated |

Measured for this document on the current ATT&CK release: v0 builds **4,841 documents** (706 techniques, 1,773 detection analytics, 1,120 “documented activity” lists) totalling about **4.1M characters, roughly 1M tokens**. So the T4 profile’s 1M-token budget uses all of ATT&CK once, and the large profile’s 5M-token budget cannot be filled without extra text.

**Needed for code review (next direction)**

| Dataset | Languages | Size | Why |
| --- | --- | --- | --- |
| [PrimeVul](https://arxiv.org/abs/2403.18624) | C/C++ | \~236k functions, paired subset | Cleaner labels, time-ordered split; the standard realistic test |
| [CleanVul](https://arxiv.org/abs/2411.17274) | Java, Python, JS, C#, C, C++ | 8,203 functions | \~90.6% label correctness |
| [TitanVul / BenchVul](https://arxiv.org/abs/2507.21817) | Multi | 38,863 functions | Large; BenchVul is a hand-checked test of the top 25 weakness types |
| [R2Vul data](https://github.com/martin-wey/R2Vul) | C#, JS, Java, Python, C | \~18k | Ready-made good/bad explanation pairs; licence not stated |
| [MoreFixes](https://zenodo.org/records/20702039) | Any | 26,617 CVEs, 6,945 repos | Raw fix commits to mine Python/JS examples; CC BY 4.0 |
| [SecCodePLT](https://huggingface.co/datasets/Virtue-AI-HUB/SecCodePLT) | Mostly Python | Large | Has executable tests, so fixes can be checked |

Python and JavaScript vulnerable examples are scarce: most strong published results are on C/C++.

### 3.5 Benchmarks

| Benchmark | Measures | Used for |
| --- | --- | --- |
| [SecQA](https://huggingface.co/datasets/zefang-liu/secqa), [CyberMetric](https://github.com/cybermetric/CyberMetric), [CTIBench-MCQ](https://arxiv.org/abs/2406.07599) | Security knowledge, multiple choice | v0 |
| PrimeVul paired, [JitVul](https://arxiv.org/abs/2503.03586), BenchVul | Vulnerability detection on real code, vulnerable and fixed versions | Code-review model |
| [CyberGym](https://arxiv.org/abs/2506.02548), [Cybench](https://arxiv.org/abs/2408.08926) | Agents on real vulnerabilities and capture-the-flag tasks | Agent stage |

Reference points on CTIBench-MCQ from its paper: GPT-4 71.0%, Llama-3-70B 65.7%, Llama-3-8B 61.3%.

## 4. Method: how we chose it and what we built

### 4.1 Decisions, in the order we made them

| # | Question | Decision | Reason |
| --- | --- | --- | --- |
| 1 | Prompt a large model, or train our own? | Train a small model | Code and logs stay private; one GPU; far cheaper per request (§2.1) |
| 2 | Plain fine-tuning, or distillation? | Distillation | Every strong small security model in §3.1 learned from a larger teacher |
| 3 | Learn from teacher text or teacher probabilities? | Probabilities (white-box) where the tokenizer matches; checked teacher text otherwise | Probabilities carry more information per token; closed APIs don’t expose them and their terms forbid training on outputs |
| 4 | Train on fixed text or the student’s own answers? | Both: fixed text first, own answers second | Fixed text adds knowledge; own answers fix exposure bias. Qwen3 and Thinking Machines use this order (§3.3) |
| 5 | Which KL in each stage? | Forward KL + CE on fixed text; reverse KL on own answers | Forward KL spreads knowledge; reverse KL makes a small model commit (§2.3). Still to be tested |
| 6 | Which models? | Qwen3 family | Apache-2.0; one tokenizer across 0.6B–32B; Qwen built its small models with this exact recipe |
| 7 | Full training or adapters? | LoRA, merged after each stage | Fits a 16 GB GPU; each stage starts from the previous result |
| 8 | Which task first? | v0: general security Q&A, to prove the pipeline. Next: code review | General Q&A has free data and benchmarks; code review is where a small model can win (§4.4) |

### 4.2 The v0 pipeline

v0 is one notebook, [distill.ipynb](../distill.ipynb). Diagram at the end of this section.

| Stage | Data | Loss | What it adds | Why this design |
| --- | --- | --- | --- | --- |
| 1. Domain distillation | ATT&CK text, \~1M tokens | 0.5 CE + 0.5 forward KL, T = 1 | Security facts and vocabulary | CE teaches facts a general teacher may lack; KL transfers how the teacher models the text |
| 2. Fine-tune + distil | 4,000 Fenrir Q&A pairs | 0.5 CE + 0.5 forward KL, **answer tokens only** | Answering in a useful format | Reference answers give content; teacher probabilities add alternatives. The question is not trained on, so the model learns to answer, not to ask |
| 3. On-policy distillation | 800 questions (half Fenrir, half “explain ATT&CK technique X”) | Reverse KL on the student’s own answers, exact over the full vocabulary | Fixes the mistakes the student actually makes | Same method as Qwen3, [GKD](https://arxiv.org/abs/2306.13649), [MiniLLM](https://arxiv.org/abs/2306.08543) and [CT0](https://arxiv.org/abs/2610.16550) |
| Select | Benchmark dev split | Highest average dev accuracy | Ships the best stage, not the last | If a stage hurts, the earlier model ships |

**Stage 3 details and why**

- **The student samples at temperature 1, no top-k or top-p.** Training states must come from the student’s real distribution.
- **Exact reverse KL over all \~151k tokens.** The teacher runs locally, so we have every probability. APIs would force a one-sample estimate with much more noise.
- **Half the prompts carry a system message** such as “Think step by step and explain your reasoning”. This borrows [Orca](https://arxiv.org/abs/2306.02707)’s idea of transferring explanations, but through the teacher’s scores instead of copied text.
- **Learning rate 4× lower than stages 1–2.** Each update changes the next samples, so smaller steps keep training stable.
- **Qwen3 “non-thinking” mode.** Thinking traces run to thousands of tokens; too slow to sample on a T4.

### 4.3 Implementation choices

| Choice | Reason |
| --- | --- |
| Teacher must share the student’s tokenizer; notebook checks and stops otherwise | Losses compare token by token (§2.2) |
| Only real vocabulary ids compared | Output layers can be padded beyond the real vocabulary |
| LoRA on every attention and MLP layer, not the output layer | All-layer adapters work markedly better ([QLoRA](https://arxiv.org/abs/2305.14314)); the output layer is huge |
| LoRA rank 8 / 16 / 32 by student size, alpha = 2 × rank | More capacity for larger students; common default |
| Student weights in fp32, teacher in half precision | Small LoRA updates stay accurate; teacher only runs inference |
| bf16 only on GPUs with compute capability 8.0+; teacher reloaded in fp32 if fp16 overflows | T4 emulates bf16 slowly; fp16 can overflow |
| Loss is a per-token mean, and the trainer is told so | Otherwise recent `transformers` versions skip dividing by gradient-accumulation steps |
| Gradient clipping at 1.0 | Guards against spikes, especially in stage 3 |
| 8-word overlap check removes training text that matches any benchmark question | Stops test questions leaking into training ([GPT-3](https://arxiv.org/abs/2005.14165) used 13 words; many questions are shorter) |
| Benchmarks split 30% dev / 70% test | The best stage is picked on dev, so the reported test score never influenced a choice |
| Multiple choice scored by the most likely answer letter | No text parsing; avoids the “educator effect”, where explanation-trained models ignore “answer with a letter” ([Kilic et al., 2026](https://aclanthology.org/2026.nlpaics-1.6/)) |
| Saved model reloaded and checked for identical perplexity | Catches save or merge errors |

**Hardware profiles**

| Profile | Teacher → student | GPU | Training data | Optimizer steps (stages 1 / 2 / 3) |
| --- | --- | --- | --- | --- |
| `cpu` | SmolLM2-360M → SmolLM2-135M | none | tiny demo | — |
| `gpu` | Qwen3-1.7B → Qwen3-0.6B | 16 GB (Colab T4) | 1M tokens, 4k Q&A, 800 prompts | \~122 / 250 / 50 |
| `gpu-large` | Qwen3-8B → Qwen3-1.7B | 40 GB+ | up to 5M tokens, 20k Q&A, 3k prompts | up to \~305 / 1,250 / 188 |
| `gpu-security` | Foundation-Sec-8B-Instruct → Llama-3.2-1B | 40 GB+ | as above | as above |

Step counts are computed from the settings; run times are not yet measured (README estimate for `gpu`: 1.5–3 hours).

### 4.4 Where the method goes next: the code-review model

v0’s data teaches security *knowledge*. ATT&CK describes attacker behaviour and Fenrir is general Q\&A; neither teaches reading code. The literature shows small models win on **narrow, checkable decisions**, so the plan ([STRATEGY\_CODE\_REVIEW\_MODEL.md](STRATEGY_CODE_REVIEW_MODEL.md)) moves to code review for Python and JavaScript first.

1. **Baselines first.** Run VulnLLM-R-7B, R2Vul, CodeQL, Semgrep and a frontier model on our own paired test set. This sets the bar and may show an existing model is already good enough.
2. **Data.** Real code with labels; every vulnerable function paired with its fixed version; call-graph context; time-ordered and repository-level splits; decontaminated.
3. **Teacher explanations, checked.** An open teacher explains each sample several times; keep only those that reach the correct label; keep one wrong explanation per item for preference training.
4. **Short fine-tuning (cold start).** QLoRA on kept explanations, plus teacher-probability KL where the tokenizer matches. Kept short so later refinement has room (§3.2).
5. **Refinement: the main experiment.** Compare A) ORPO on good vs bad explanations (R2Vul), B) GRPO with a reward for verdict + root cause + CWE (VulAgentRL), C) on-policy distillation (v0 stage 3). Published results disagree, so we test all three.
6. **Calibration.** A confidence threshold to cut false alarms; abstain when the function alone is not enough.
7. **Evaluation.** Paired, out-of-distribution, mostly-safe test sets, same budget for every baseline, confidence intervals.

**What carries over from v0:** the white-box distillation losses, on-policy stage, tokenizer check, LoRA handling, decontamination and dev/test selection. **What changes:** the data, the task output (structured JSON), the evaluation, and possibly preference or RL stages.

Candidate models for v1: student Qwen3.5-4B / 9B or Qwen3-8B (simpler tooling); same-family teacher Qwen3-32B or Qwen3.5-27B for probabilities; large open reasoning models (e.g. gpt-oss-120b, DeepSeek-R1) for explanation text.

Figure: the v0 pipeline.

![v0 pipeline](img/v0-pipeline.png)

## 5. Evaluation, open doubts and next steps

### 5.1 How we will judge success

| Level | Metric | Meaning |
| --- | --- | --- |
| v0 | Test accuracy on SecQA, CTIBench-MCQ, CyberMetric | Security knowledge; 25% is random guessing |
| v0 | Perplexity on held-out ATT&CK text and Fenrir answers | Did domain knowledge move, even if accuracy is flat? |
| v0 | Teacher agreement: share of positions where student and teacher pick the same top token | Did imitation work? |
| v1 | Pair-correct: vulnerable **and** fixed version both judged right | The realistic detection measure |
| v1 | F1 on mostly-safe code (≥ 1 vulnerable : 8 safe) | Real code is mostly safe; accuracy alone misleads |
| v1 | CWE, location, fix passes tests, explanation rated by two LLM judges + human sample | Quality of the review, not just the verdict |
| v1 | Latency, GPU memory, cost per review | “Small beats large” is partly a cost claim |

For a credible “beats large models” claim: same test, same prompt and context budget for every model, data dated after the models’ training cut-offs, and significance tests over several seeds.

### 5.2 Open doubts

| # | Doubt | Why it matters | How we resolve it |
| --- | --- | --- | --- |
| 1 | **No real-model results yet** | Every gain is a hypothesis until the GPU run | Run the `gpu` profile on a T4 and record `metrics.json` |
| 2 | **CTIBench may overstate stage 1.** 1,578 of its 2,400 questions were written by GPT-4o from MITRE pages ([CTIBench](https://arxiv.org/abs/2406.07599)). Stage 1 trains on ATT&CK. The 8-word check will not catch reworded questions | A CTIBench gain may mean “read the source”, not “learned security” | Report CTIBench separately; run stage 1 on/off; score the non-MITRE questions alone |
| 3 | **Benchmarks are small.** At 60% accuracy, 95% margin is about ±7.8 points on 150 questions, ±5.1 on 350 (computed) | Differences between stages of a few points may be noise; dev-set stage choice is noisy too | Report confidence intervals; several seeds; combine dev sets |
| 4 | **Short questions escape the overlap check.** 22 of 500 CyberMetric questions have fewer than 8 words (measured) | A few leaks possible | Lower the n-gram size for short questions, or exact-match them |
| 5 | **Stage 3 is short on a T4:** 50 optimizer steps of 16 answers | Thinking Machines needed \~150 steps with far larger batches | Use `gpu-large`, or raise `opd_prompts` |
| 6 | **Teacher may not know enough.** Qwen3-1.7B is a small teacher | On-policy distillation fails if the teacher adds nothing new ([Li et al.](https://arxiv.org/abs/2604.13016)) | Check the teacher beats the student on dev before training; prefer 8B+ teachers |
| 7 | **Loss weights, temperature and KL direction untuned** | Starting values only (§2.4); literature is split (§2.3) | Sweep CE/KL {1/0, 0.5/0.5, 0.2/0.8}, T {1, 2}, forward vs reverse vs JSD in stage 3 |
| 8 | **Knowledge benchmarks ≠ agent skill** | Multiple-choice scores do not show the model can review code or act as an agent | Move to v1 benchmarks (§5.1) |
| 9 | **Which refinement wins for code review?** ORPO, GRPO and on-policy distillation disagree across papers | Picks stage 5 of v1 | The main v1 experiment (§4.4) |
| 10 | **Context ceiling.** \~70% of real pairs need code outside the function | A function-only model will stall | Add call-graph retrieval; allow “undecidable” |
| 11 | **Safety.** Security fine-tuning can weaken refusals of harmful requests | Release risk | Test refusals before any release; Fenrir includes refusal examples |
| 12 | **`gpu-security` profile:** Llama 3.1 and 3.2 chat templates differ; the teacher scores text in the student’s template | Small mismatch in teacher scores | Minor; check if that profile is used |
| 13 | **IP and publication.** The repository is public, and India requires absolute novelty for patents | A novel idea committed publicly can no longer be patented; employer IP terms may apply to this work | Keep new ideas out of the public repo until a filing decision; confirm ownership with the employer first |

### 5.3 Next steps

1. Run v0 on a Colab T4; record scores per stage.
2. Ablations: each stage on/off; KL settings in doubt 7; teacher-vs-student check (doubt 6).
3. Fix the evaluation issues in doubts 2–4.
4. Start v1 stage 0: baselines on a small paired Python/JS test set.
5. Build the v1 data pipeline from MoreFixes, CleanVul and SecCodePLT.

### 5.4 Questions to expect

| Question | Short answer |
| --- | --- |
| Why not just use GPT or Claude? | Code stays private, cost per review is far lower, and we can tune it to our task. Their terms also bar training on their outputs |
| Why distillation and not only fine-tuning? | Every strong small security model learned from a teacher; teacher probabilities carry more signal than one correct answer |
| Why three stages? | Stage 1 adds knowledge, stage 2 the answer format, stage 3 fixes the student’s own mistakes. Stage 3 fails without the first two |
| Why on-policy distillation instead of RL? | In Qwen3 it scored higher at about 1/10 the GPU-hours. For code review we still test RL, because there labels make rewards checkable |
| Has this been done before? | For security knowledge and C/C++ detection, yes. Small Python/JS code review with explanations and fixes is much less covered |
| What is new about ours? | Not yet established. Candidates: Python/JS focus, comparing the three refinement methods under one paired evaluation, cost-normalised results |
| What do we need? | One 16 GB GPU for v0; 24–80 GB GPUs for v1 training; time to build the paired dataset |

### 5.5 Sources

Opened for this document: [Qwen3 report](https://arxiv.org/abs/2505.09388) · [Thinking Machines, on-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) · [MiniLLM](https://arxiv.org/abs/2306.08543) · [GKD](https://arxiv.org/abs/2306.13649) · [Wu et al., forward vs reverse KL](https://arxiv.org/abs/2404.02657) · [Li et al., Rethinking OPD](https://arxiv.org/abs/2604.13016) · [Belcak et al., SLMs for agents](https://arxiv.org/abs/2506.02153) · [R2Vul](https://arxiv.org/abs/2504.04699) · [VulnLLM-R](https://arxiv.org/abs/2512.07533) · [VulAgentRL](https://arxiv.org/abs/2607.26656) · [From SFT to RL](https://arxiv.org/abs/2602.14012) · [Interprocedural-ceiling replication](https://huggingface.co/datasets/Euraika/VulnLLM-R-Interprocedural-Ceiling) · [CyberPal 2.0](https://arxiv.org/abs/2510.14113) · [Foundation-Sec-8B-Reasoning](https://arxiv.org/abs/2601.21051) · [CT0](https://arxiv.org/abs/2610.16550) · [CTIBench](https://arxiv.org/abs/2406.07599).

From the repository’s [literature review](KNOWLEDGE_BASE.md), which lists \~60 more: Hinton 2015, Alpaca, Orca, LoRA, QLoRA, DPO, ORPO, GRPO, PrimeVul, CleanVul, TitanVul, MoreFixes, SecCodePLT, JitVul, CyberGym, Cybench.

Measured for this document: ATT&CK document and token counts, CyberMetric overlap check and benchmark margins, the KL worked example and figures, and step counts, all from the current repository code and public data.
