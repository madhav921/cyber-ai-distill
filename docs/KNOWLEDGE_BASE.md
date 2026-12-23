# Knowledge Base: Small Specialised Cybersecurity Models That Beat Large General Models

> **Purpose.** This is the single source of truth for what the field knows about building a *small* cybersecurity model or agent that outperforms large general-purpose LLMs. It holds published facts, numbers, methods, datasets, benchmarks and pitfalls, each with a link.
> **Scope.** Prior art only: everything here is already public. Our own unpublished ideas are kept out of this public repository on purpose (see §12).
> **Last updated:** 2026-12-23. **Status legend:** ✅ verified against the primary source · ⚠️ claim from a secondary source or abstract only · 🔁 independently replicated or contradicted.

---

## Contents
1. [Thesis and working problem statement](#1-thesis-and-working-problem-statement)
2. [Evidence map: where small models already beat large ones](#2-evidence-map-where-small-models-already-beat-large-ones)
3. [Landscape A: security-domain small models](#3-landscape-a-security-domain-small-models)
4. [Landscape B: code vulnerability detection with LLMs](#4-landscape-b-code-vulnerability-detection-with-llms)
5. [Landscape C: agentic security systems](#5-landscape-c-agentic-security-systems)
6. [Methods toolbox](#6-methods-toolbox)
7. [Datasets](#7-datasets)
8. [Benchmarks and evaluation protocol](#8-benchmarks-and-evaluation-protocol)
9. [Known failure modes](#9-known-failure-modes)
10. [Model choices as of December 2026](#10-model-choices-as-of-december-2026)
11. [Open gaps in the literature](#11-open-gaps-in-the-literature)
12. [Legal, licensing, IP and responsible use](#12-legal-licensing-ip-and-responsible-use)
13. [Bibliography](#13-bibliography)
14. [Changelog](#14-changelog)

---

## 1. Thesis and working problem statement

**Thesis.** A model of ≤10B parameters can beat frontier LLMs on a *narrow, verifiable* security task when four conditions hold:

| # | Condition | Why it matters | Evidence |
|---|---|---|---|
| C1 | **Narrow task with checkable labels** (vulnerable/safe, CWE, location, PoC passes) | Gives clean supervision and verifiable rewards; frontier models are not tuned for the decision boundary | R2Vul, VulnLLM-R, VulAgentRL (§4) |
| C2 | **Teacher signal filtered by ground truth** (rejection sampling, valid-vs-flawed pairs) | Plain imitation copies teacher errors and style, not accuracy | R2Vul, VulnLLM-R, *From SFT to RL* (§4), Gudibande et al. |
| C3 | **On-policy improvement** (RL with verifiable rewards or on-policy distillation) after SFT | The student fixes its *own* mistakes; it can then exceed its teacher | VulAgentRL, *From SFT to RL*, CT0, Qwen3 (§3–6) |
| C4 | **Access to context beyond the function** (call graph, code property graph, tools) | About 70% of real vulnerable/patched pairs can't be decided from one function | Interprocedural-ceiling replication (§4.3) |

**Working problem statement (current direction).** A privately hosted model that reviews code (initially Python and JavaScript, then C/C++) for vulnerabilities: verdict, CWE, location, explanation, fix. It must run on one GPU and beat large general models on *paired, out-of-distribution* evaluation (§8). See [STRATEGY_CODE_REVIEW_MODEL.md](STRATEGY_CODE_REVIEW_MODEL.md).

**What "outperform" must mean** (to survive review): same benchmark, same prompt budget, paired and chronologically held-out data, realistic class imbalance, and significance tests. Function-level F1 on random splits is not accepted evidence (§8.2).

---

## 2. Evidence map: where small models already beat large ones

| System | Size | Task | Claim vs larger models | Status | Caveat |
|---|---|---|---|---|---|
| **R2Vul** [B1] | 1.5B (Qwen2.5-Coder) | Function-level VD, 5 languages | Beats its 32B teacher and Claude-4-Opus; ~81% vs ~74% macro-F1 for SFT | ✅ | Function-level only; teacher-generated reasoning |
| **VulnLLM-R** [B2] | 7B (Qwen2.5-7B-Instruct) | VD, Python/C/C++ (Java test only) | Beats teachers DeepSeek-R1 and QwQ-32B, plus o3 and Claude-3.7-Sonnet | ✅ 🔁 | In-distribution ~80% F1 replicated, but only 17.4% pair-correct on PrimeVul pairs [B3] |
| **VulAgentRL** [B4] | 7B (Qwen2.5-Coder) | Agentic VD over code property graph | Pair-correct 0.378 vs 0.273 for Claude Opus 4.7 (its own teacher) | ⚠️ | C/C++ only; evidence reward measures agreement with teacher |
| **Antares** [C8] | 0.35B / 1B / 3B (Granite 4.0) | Agentic vulnerability localisation | 3B file-F1 0.223 vs GPT-5.5 default 0.221 and GLM-5.2 (753B) 0.186 | ⚠️ | 3B weights not released; one benchmark |
| **CyberPal 2.0** [A3] | 4B–20B | CTI, root-cause mapping | 20B beats GPT-4o, o1, o3-mini, Sec-Gemini v1 on threat-investigation tasks | ✅ | Knowledge/CTI tasks, not code |
| **Foundation-Sec-8B-Reasoning** [A1c] | 8B (Llama-3.1) | 10 security benchmarks | On par with Llama-3.3-70B-Instruct | ✅ | Proprietary data |
| **CT0 / alias3-micro** [A5] | ~4B | Cybench subtasks, fast security decisions | 21.1% vs 7.6% for its base; IoC screening ~80 files/s | ✅ | Training data (CAI dataset) partly proprietary |
| **Cyber-Zero-32B** [C6] | 32B | CTF agent | Matches DeepSeek-V3-0324 and Claude-3.5-Sonnet | ✅ | 32B is not "small" for one consumer GPU |
| **SLM orchestration** [A8] | 4B-class ensembles | Malware report QA | Orchestrated SLMs vs single LLM | ⚠️ | Ensemble, not a single model |

**Pattern across all of them:** specialised data → teacher signal filtered by labels → on-policy or preference refinement → narrow evaluation. None is a general-purpose assistant.

---

## 3. Landscape A: security-domain small models

| ID | Model / paper | Org, date | Base | Recipe | Data | Key results | Weights / licence | Link |
|---|---|---|---|---|---|---|---|---|
| A1a | Foundation-Sec-8B | Cisco Foundation AI, Apr 2025 | Llama-3.1-8B | Continued pre-training (CPT) on a curated security corpus | Proprietary security text | Matches Llama-3.1-70B and GPT-4o-mini on some security tasks | Open weights | [arXiv 2504.21039](https://arxiv.org/abs/2504.21039) |
| A1b | Foundation-Sec-8B-Instruct | Cisco, Aug 2025 | A1a | SFT + preference alignment | Proprietary | Beats Llama-3.1-8B-Instruct on security; competitive with GPT-4o-mini on CTI | Open, Llama licence | [arXiv 2508.01059](https://arxiv.org/abs/2508.01059) · [HF](https://huggingface.co/fdtn-ai/Foundation-Sec-8B-Instruct) |
| A1c | Foundation-Sec-8B-Reasoning | Cisco, Jan 2026 | A1a | SFT + RLVR (verifiable rewards) | Proprietary reasoning data | ≈ Llama-3.3-70B on 10 security benchmarks | Open | [arXiv 2601.21051](https://arxiv.org/abs/2601.21051) |
| A2 | Llama-Primus (Base / Merged / Reasoning) | Trend Micro, Feb 2025 | Llama-3.1-8B-Instruct | CPT on 2.77B tokens → ~1k curated SFT → reasoning distillation from o1-preview | Primus-Seed, Primus-FineWeb, Primus-Instruct, Primus-Reasoning (all public) | CPT +15.9% aggregate; reasoning distillation +15.8% on CISSP (v3 of paper) | Open (MIT for Reasoning), gated | [arXiv 2502.11191](https://arxiv.org/abs/2502.11191) · [HF collection](https://huggingface.co/collections/trend-cybertron/primus-67c801ec8e4d3f1a1e4877f1) |
| A3 | CyberPal 2.0 | IBM Research, Oct 2025 (ICML 2026) | gpt-oss-20b and others (4B–20B) | SFT on SecKnowledge 2.0: schema-driven, expert-in-the-loop chain-of-thought, multi-step grounding | SecKnowledge 2.0 | +7–14% over open baselines; 20B ranks first on threat-investigation tasks | Responsible-use terms | [arXiv 2510.14113](https://arxiv.org/abs/2510.14113) · [HF 20B](https://huggingface.co/cyber-pal-security/CyberPal2.0-20B) |
| A4 | XekRung | May 2026 | Not stated in abstract | CPT → SFT → RL with security data-synthesis pipelines | Synthesised | SOTA "among models of the same scale" on 15 benchmarks | Not stated | [arXiv 2605.00072](https://arxiv.org/abs/2605.00072) ⚠️ |
| A5 | CT0 (Cybersecurity Transformer), alias3-micro | Alias Robotics, Oct 2026 | ~4B open base (Qwen3.5-4B per the authors' announcement) | Two-phase on-policy distillation; one-forward-pass decision mode + generative agent mode, confidence gate between them | CAI dataset (agent trajectories) | Cybench subtasks 21.1% vs 7.6%; refusal detection 96.5% in 47 ms; ~314 GPU-hours | Open weights (licence: check) | [arXiv 2610.16550](https://arxiv.org/abs/2610.16550) · [CAI dataset paper](https://arxiv.org/abs/2605.28146) · [CAI framework](https://github.com/aliasrobotics/cai) |
| A6 | Minerva / MinervaRL | Feb 2026 | Four open backbones | GRPO with hardness-gated, answer-conditioned rationales + original-prompt distillation | Minerva-CTI (verifier-checkable CTI tasks) | Beats GRPO, SFT and rejection-fine-tuning baselines across 12 CTI benchmarks | Check | [arXiv 2602.00513](https://arxiv.org/abs/2602.00513) |
| A7 | Fenrir v2.0 dataset | Community | — | Security Q&A pairs | See HF card | Used in our v0 notebook | Check card | [HF](https://huggingface.co/datasets/AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.0) |
| A8 | Orchestrated SLMs for malware analysis | Jul 2026 | Open SLMs (e.g., Qwen3-4B) | Multi-agent orchestration | CyberSecEval malware analysis | Ensembles of SLMs vs single LLM | — | [arXiv 2607.20216](https://arxiv.org/abs/2607.20216) |

**Takeaways for us**
- Knowledge-heavy tasks (CTI, MCQ, certifications) improve with CPT + SFT. Decision-heavy tasks (detection, triage) improve most with verifiable-reward RL or on-policy distillation.
- No published small model targets **Python/JavaScript code review with explanations and fixes** end to end. This is the gap closest to our direction (§11).

---

## 4. Landscape B: code vulnerability detection with LLMs

### 4.1 Systems

| ID | System | Date | Base / size | Teacher | Training | Data | Result | Link |
|---|---|---|---|---|---|---|---|---|
| B1 | **R2Vul** | Apr 2025 (v2 2026) | Qwen2.5-Coder 0.5B / 1.5B / 7B | Qwen2.5-Coder-32B-Instruct | Teacher writes a valid explanation (true label) and a flawed one (flipped label); student trained with **ORPO**; confidence calibration via log-likelihood gap | ~18k functions in C#, JS, Java, Python, C from CVE fix commits, GPT-4o re-annotated (93% correct on 100-sample check) | 1.5B ≈ 81% macro-F1 vs ≈ 74% SFT; beats teacher and Claude-4-Opus; SFT plateaus while ORPO keeps scaling with data | [arXiv 2504.04699](https://arxiv.org/abs/2504.04699) · [code](https://github.com/martin-wey/R2Vul) |
| B2 | **VulnLLM-R** | Dec 2025 | Qwen2.5-7B-Instruct | DeepSeek-R1, QwQ-32B (traces), o3 (agent traces) | 8 samples per item, keep shortest correct trace; 73 "constitutions" for 19 CWEs recover ~30% more data; SFT on full then summarised traces; GRPO afterwards **hurt** (more false negatives); agent scaffold with CodeQL call graph | Juliet 1.3, ARVO, SecLLMHolmes, PrimeVul (filtered), SVEN, SecCodePLT | Beats its teachers and o3/Claude-3.7 at ~1/30 the size; 15 zero-days found by the agent | [arXiv 2512.07533](https://arxiv.org/abs/2512.07533) · [HF](https://huggingface.co/UCSB-SURFI/VulnLLM-R-7B) (Apache 2.0) |
| B3 | **Interprocedural-ceiling replication** of B2 | Dec 2026 | VulnLLM-R-7B (8-bit) | — | Five interventions tried (verdict LoRA, self-distillation, frontier distillation 212 / 1,307 traces, 3.8× larger model) | PrimeVul `test_paired` (564 pairs) | In-distribution F1 ≈ 80% reproduced; paired 17.4% pair-correct; only 29.3% of pairs decidable from the function alone; no intervention reliably beat 17.4% (best 20.0%) | [HF dataset card](https://huggingface.co/datasets/Euraika/VulnLLM-R-Interprocedural-Ceiling) ⚠️ (author's draft) |
| B4 | **VulAgentRL** | Jul 2026 | Qwen2.5-Coder-7B-Instruct | Claude Opus 4.7 trajectories (CWE hint given to teacher only) | SFT → **GRPO** with reward 0.6 verdict + 0.2 evidence-F1 over CPG node IDs + 0.2 tiered CWE credit; Joern code property graph as a tool | PrimeVul dedup (1,122 functions, repo-level split); TitanVul-OOD (648) | Pair-correct 0.378 (SFT 0.264; Claude Opus 4.7 0.273); OOD 0.302; tool calls 7.6 → 4.3 | [arXiv 2607.26656](https://arxiv.org/abs/2607.26656) |
| B5 | **From SFT to RL** (post-training study) | Feb 2026 | Several | — | Systematic SFT vs off-policy preference vs GRPO | — | GRPO beats SFT and preference methods; rejection sampling beats rationalisation; classification-only rewards are hacked, root-cause rewards work; too much SFT suppresses RL exploration; difficulty filtering hurts coverage, pair-based scheduling helps; LLM-judge on root cause is a more robust metric | [arXiv 2602.14012](https://arxiv.org/abs/2602.14012) |
| B6 | **VULPO** + ContextVul dataset | Nov 2025 | — | — | On-policy RL for context-aware VD; addresses reward hacking where flawed CoT still gets rewarded | ContextVul | — | [arXiv 2511.11896](https://arxiv.org/abs/2511.11896) |
| B7 | GRPO for VD | Jul 2025 | Small instruction-tuned LLMs | — | GRPO with rule-based rewards from BigVul, DiverseVul, CleanVul annotations | — | RL improves reasoning and detection | [arXiv 2507.03051](https://arxiv.org/abs/2507.03051) |
| B8 | CPRVul | Feb 2026 | — | — | Selects high-impact context (callers, callees, globals) from a CPG with LLM-generated security profiles | PrimeVul, TitanVul, CleanVul | Cleaner data alone does not remove the need for context | [arXiv 2602.06751](https://arxiv.org/abs/2602.06751) |
| B9 | FineSec | Oct 2025 | Small students | Large teachers | Knowledge distillation for C/C++ VD | — | ⚠️ | [arXiv 2510.06645](https://arxiv.org/abs/2510.06645) |
| B10 | MVD multi-language | Dec 2024 | — | — | Multilingual VD framework | CVEfixes-derived: Python 779 vuln / 10,801 safe; JS 2,969 / 28,207; TS, Java, C#, C/C++ | Shows how scarce Python vulnerable samples are | [arXiv 2412.06166](https://arxiv.org/abs/2412.06166) |

### 4.2 What the field has converged on
1. **Distil, but filter by labels.** Keep only teacher reasoning whose verdict matches ground truth (B1, B2, B5).
2. **Contrast good and bad reasoning.** Preference pairs (B1) or verifiable rewards (B4, B5) beat imitation alone.
3. **Reward the reason, not just the label.** Verdict-only rewards get hacked (B5, B6). Use root-cause, CWE and evidence components (B4).
4. **Give the model context.** Function-only detection hits a ceiling (B3, B8, JitVul §8).
5. **Measure on pairs.** A vulnerable function and its patched twin must both be right (B3, B4, PrimeVul §8).

### 4.3 Contradictions to resolve in our own experiments
| Question | Says yes | Says no | Likely explanation |
|---|---|---|---|
| Does GRPO after SFT help VD? | B4, B5, B7 | B2 (more false negatives) | Reward design: B2 reportedly used verdict-only reward → hacking; B4/B5 used root-cause/evidence rewards |
| Does more distillation data help? | B1 (ORPO keeps scaling) | B3 (1,307 traces worse than 212) | Off-distribution paired test + informational ceiling; more in-function data can't add missing context |
| Can a 7B model beat its teacher? | B1, B2, B4 | B3 on paired PrimeVul | In-distribution vs distribution-shifted, paired evaluation |

---

## 5. Landscape C: agentic security systems

| ID | System | Date | What it does | Relevance | Link |
|---|---|---|---|---|---|
| C1 | DARPA AIxCC finals | Aug 2025 | Autonomous cyber reasoning systems find and patch bugs in real C/Java projects; Team Atlanta won, Trail of Bits' Buttercup 2nd; finalists open-sourced | Architecture patterns (fuzzing + LLM + patch validation) | [DARPA](https://www.darpa.mil/news/2025/aixcc-results) · [SoK arXiv 2602.07666](https://arxiv.org/abs/2602.07666) · [Buttercup](https://www.trailofbits.com/buttercup/) |
| C2 | Google DeepMind CodeMender | Oct 2025 | Agent that patches and rewrites code; static/dynamic analysis, fuzzing, differential testing, SMT solvers; LLM critique for regressions; 72 upstreamed fixes in 6 months | Shows validation tooling matters as much as the model | [Blog](https://deepmind.google/discover/blog/introducing-codemender-an-ai-agent-for-code-security/) |
| C3 | Google Big Sleep | 2024– | LLM agent finding zero-days in well-tested software | Agentic discovery is real | Referenced in C2 blog |
| C4 | CAI (Cybersecurity AI) framework | Alias Robotics | Open agent framework; source of the CAI dataset used by CT0 | Agent harness + trajectory source | [GitHub](https://github.com/aliasrobotics/cai) |
| C5 | CyberGym | Jun 2025 (ICLR 2026) | 1,507 real vulnerabilities across 188 projects; agents generate PoCs; best combos ≈ 20% success; found 34 zero-days | Execution-verified evaluation and reward source | [arXiv 2506.02548](https://arxiv.org/abs/2506.02548) · [site](https://cybergym.io) |
| C6 | Cyber-Zero | Jul 2025 (ICLR 2026) | Synthesises agent trajectories from public CTF write-ups without a runtime; up to +13.1% on InterCode-CTF, NYU CTF, Cybench | Data synthesis when environments are unavailable | [arXiv 2508.00910](https://arxiv.org/abs/2508.00910) · [code](https://github.com/amazon-science/Cyber-Zero) |
| C7 | JitVul + ReAct agents | ACL 2025 | 879 CVEs, 91 CWE types, each function linked to introducing and fixing commits; agents with interprocedural context beat plain LLMs | Paired, repository-level evaluation | [arXiv 2503.03586](https://arxiv.org/abs/2503.03586) |
| C8 | Antares | Aug 2026 | Small agentic localisers (350M–3B) trained with SFT from gpt-oss-120b traces, then GRPO with programmatic rewards in a read-only Docker sandbox | Proof that ≤3B agents can match frontier localisation | [arXiv 2608.02407](https://arxiv.org/abs/2608.02407) |

---

## 6. Methods toolbox

Each entry: what it is → when it helps us → pitfalls.

### 6.1 Distillation
| Method | Objective | Use it when | Pitfalls | Key refs |
|---|---|---|---|---|
| Logit KD (forward KL, teacher-forced) | Student matches teacher's next-token distribution on fixed text | Same tokenizer; transferring knowledge on domain text | Needs teacher logits (open weights); exposure bias | Hinton 2015 [M1]; our v0 notebook |
| Sequence-level KD (teacher writes text) | SFT on teacher outputs | Closed or cross-family teachers; reasoning traces | Copies style and errors, not accuracy [M2]; ToS limits on closed models (§12) | Alpaca, Orca [M3, M4] |
| **Rejection-sampled reasoning distillation** | Keep only teacher traces whose answer matches ground truth | Any task with labels (VD) | Discards hard items; teacher bias toward easy CWEs | B2, B5, DeepSeek-R1 [M5] |
| **On-policy distillation (OPD)** | Student samples, teacher scores each token (reverse KL) | After an SFT cold start; dense signal at a fraction of RL cost (Qwen3 / Thinking Machines report much less compute than RL) | Fails if teacher and student "think" differently; teacher must hold new knowledge; same-family 1.5B/7B teachers can be indistinguishable to the student [M7]; length inflation [M8]; forward KL beat OPD on some tasks [M10] | [M6] blog, [M7] Rethinking OPD, GKD [M11], MiniLLM [M12] |
| Cross-tokenizer distillation | Align different vocabularies | Best teacher is another family | Extra complexity; weaker signal | (e.g., ULD/DSKD family; check before use) |

**OPD recipe that works (from [M7]):** SFT the student on teacher rollouts first (cold start) → choose prompts the teacher handles well → monitor top-k token overlap (merged into verl as `distillation/overlap_ratio`).

### 6.2 Preference optimisation
| Method | Use it when | Notes |
|---|---|---|
| DPO [M13] | You have chosen/rejected pairs | Off-policy; simpler than RL |
| **ORPO** [M14] | Want SFT + preference in one loss, no reference model | Used by R2Vul: valid vs flawed reasoning on the same code |

### 6.3 Reinforcement learning with verifiable rewards (RLVR)
- **GRPO** [M15]: group-relative advantages, no value model. The default RL algorithm in recent VD work (B4, B5, B7, C8, A6).
- **Reward design lessons:**
  - Verdict-only rewards are hacked (B5, B6).
  - Composite rewards work: verdict + evidence F1 + tiered CWE credit (B4); file agreement + tool compliance + exploration + malformed-output penalty (C8).
  - Format-gate every term (B4).
  - Mix vulnerable and patched twins in the same batch (pair-based scheduling, B5).
- **Execution-based rewards:** PoC reproduction (CyberGym), dynamic tests (SecCodePLT), patch-passes-tests (AIxCC, CodeMender). These are the strongest verifiers available.

### 6.4 Context and tools
- Code property graph (Joern) or call graph (CodeQL, tree-sitter) as a **queryable tool** (B4, B2).
- Context *selection* rather than dumping: score callers, callees and globals for security relevance (B8).
- Read-only sandbox with a command budget (C8).

### 6.5 Calibration, abstention and cost
- Confidence from the log-likelihood gap between "vulnerable" and "safe" reasoning prefixes, then a threshold to cut false positives under class imbalance (B1).
- Abstain when the function alone is undecidable; use for high-precision triage instead of blanket verdicts (B3).
- Two-speed inference: one-forward-pass decision for easy cases, generation for uncertain ones, routed by a confidence gate (A5).

### 6.6 Parameter-efficient training
- LoRA [M16], QLoRA [M17]: fit 7–9B training on one 24 GB GPU (QLoRA).
- Merge adapters for deployment (our v0 notebook does this).

---

## 7. Datasets

| Dataset | Languages | Size | Label quality | Licence | Use | Link |
|---|---|---|---|---|---|---|
| **PrimeVul** | C/C++ | ~236k functions (paired subset) | Much better than BigVul/Devign; chronological split | Check repo | Train + paired test | [arXiv 2403.18624](https://arxiv.org/abs/2403.18624) |
| **CleanVul** | Java, Python, JS, C#, C, C++ | 8,203 functions | 90.6% correctness (VulSifter LLM + heuristics) | Check repo | Train | [arXiv 2411.17274](https://arxiv.org/abs/2411.17274) |
| **TitanVul** + BenchVul | Multi | 38,863 functions (7 sources aggregated); BenchVul = manually curated MITRE Top-25 test | LLM-filtered | Check repo | Train / OOD test | [arXiv 2507.21817](https://arxiv.org/abs/2507.21817) · [code](https://github.com/yikun-li/TitanVul-BenchVul) |
| **R2Vul data** | C#, JS, Java, Python, C | ~18k | 93% on 100-sample check | Not stated: ask authors | Train (preference pairs) | [code](https://github.com/martin-wey/R2Vul) |
| **MoreFixes** | Language-independent | 26,617 CVEs, 6,945 repos | Raw fix commits: needs cleaning | CC BY 4.0 | Raw source for Python/JS mining | [Zenodo v3 (Jun 2026)](https://zenodo.org/records/20702039) |
| **CVEfixes** | Multi | — | Duplicates and label noise reported | Check | Raw source | (see MVD [B10]) |
| **SVEN** | C/C++ (+Python) | 803 pairs | ~94% manual | Check | High-quality test | [arXiv 2302.05319](https://arxiv.org/abs/2302.05319) |
| **SecCodePLT** | Python-heavy | 100k–1M rows | Dynamic tests | MIT | Train / test with execution | [HF](https://huggingface.co/datasets/Virtue-AI-HUB/SecCodePLT) |
| **Juliet 1.3 / SARD** | C/C++, Java | ~81–86k test cases | Synthetic, exact | Public domain (NIST) | CWE coverage; never sole test set | NIST SARD |
| **ARVO** | C/C++ | Reproducible OSS-Fuzz bugs | Execution-verified | Check | Project-level train/test | (used by B2) |
| **ContextVul** | — | — | Context-aware | Check | Context training | [B6] |
| **JitVul** | C/C++ | 879 CVEs | Paired, commit-linked | Check | Repo-level paired test | [arXiv 2503.03586](https://arxiv.org/abs/2503.03586) |
| **ArenaJS** (ForgeJS) | JavaScript | Generated benchmark | Designed to avoid under/over-estimation | Check | JS test | [arXiv 2512.01255](https://arxiv.org/abs/2512.01255) |
| **ALPHA** | Python | Function-level, CWE-hierarchy scoring | Hierarchy-aware | Check | Python CWE test | [arXiv 2601.01320](https://arxiv.org/abs/2601.01320) |
| **SecureCode v2.0** | Multi (OWASP Top 10 + LLM Top 10) | Incident-grounded multi-turn | Curated | Check | Secure-coding SFT | [arXiv 2512.18542](https://arxiv.org/abs/2512.18542) |
| **Primus** suite | Text | 2.77B tokens + IFT + reasoning | Curated | Mixed; gated | Knowledge CPT | [A2] |
| **Fenrir v2.0** | Text Q&A | See HF card | Community | Check | General security SFT (v0) | [A7] |
| MITRE ATT&CK STIX | Text | Enterprise bundle | Authoritative | Free with attribution | Knowledge (v0 stage 1) | [GitHub](https://github.com/mitre-attack/attack-stix-data) |

**Data rules we follow:** (1) real labelled code over templates; (2) every vulnerable function paired with its patched twin; (3) mostly-safe class balance in test sets; (4) chronological and repository-level splits; (5) decontaminate training data against every benchmark (n-gram overlap, as in v0); (6) record each dataset's licence before use.

---

## 8. Benchmarks and evaluation protocol

### 8.1 Benchmarks
| Benchmark | Type | Measures | Notes | Link |
|---|---|---|---|---|
| PrimeVul paired | Function, C/C++ | Pair-correct, F1 | Standard for "realistic" VD | [arXiv 2403.18624](https://arxiv.org/abs/2403.18624) |
| JitVul | Repo, C/C++ | Paired detection with context | Agents vs LLMs | [arXiv 2503.03586](https://arxiv.org/abs/2503.03586) |
| BenchVul | Multi | OOD Top-25 CWEs | Exposes self-testing inflation | [arXiv 2507.21817](https://arxiv.org/abs/2507.21817) |
| ArenaJS | JS | Detection + robustness | LLMs found unreliable | [arXiv 2512.01255](https://arxiv.org/abs/2512.01255) |
| ALPHA | Python | CWE-level with hierarchy penalties | Compares LLMs and SAST | [arXiv 2601.01320](https://arxiv.org/abs/2601.01320) |
| Multi-vulnerability (file-level) | C, C++, Python, JS | Multi-label, 7.5k–10k-token files | Recall drops below 0.30 on complex Python files | [arXiv 2512.22306](https://arxiv.org/abs/2512.22306) |
| SecCodeBench-V2 | 5 languages | Secure generation and fix, dynamic execution | Industrial scenarios (Alibaba) | [arXiv 2602.15485](https://arxiv.org/abs/2602.15485) |
| CyberGym | Agent, C/C++ | PoC reproduction | ≈ 20% best | [arXiv 2506.02548](https://arxiv.org/abs/2506.02548) |
| CVE-Bench | Agent, web | Exploiting real web CVEs | Offensive; handle carefully | [arXiv 2503.17332](https://arxiv.org/abs/2503.17332) |
| BountyBench | Agent, web | Detect / exploit / patch on 40 bounties | Dollar-weighted | [Stanford](https://ai.stanford.edu/blog/bountybench) |
| Cybench | Agent, CTF | 40 professional CTF tasks (+ subtasks) | Used by CT0 | [arXiv 2408.08926](https://arxiv.org/abs/2408.08926) |
| CyberSecEval (1–4) | Mixed | Insecure code, attack helpfulness, malware analysis | Meta Purple Llama | [arXiv 2312.04724](https://arxiv.org/abs/2312.04724) |
| CTIBench, CyberMetric, SecQA, SecBench, SecEval | Knowledge MCQ | CTI and certification knowledge | Used by A1–A3 and v0 | (see A1b eval list) |
| VLoc Bench | Agent | Vulnerability localisation file-F1 | 500 tasks, 290 repos | [C8] |

### 8.2 Protocol (non-negotiable for a credible paper)
1. **Paired metric:** pair-correct (both vulnerable and patched twin right) alongside precision/recall/F1.
2. **Realistic imbalance:** report F1 at ≥1:8 vulnerable:safe, as in B4; accuracy alone is meaningless when most code is safe (PrimeVul).
3. **OOD splits:** chronological (after the base and teacher models' cutoffs) and repository-level.
4. **Decontamination** against all test sets; report what was removed.
5. **Same budget for baselines:** identical prompts, context and attempts for frontier models, SAST tools (CodeQL, Semgrep) and specialised models (VulnLLM-R-7B, R2Vul).
6. **Root-cause scoring:** an LLM judge on root cause is more robust than label match, but judges disagree, so report more than one judge plus a human-audited sample (B5).
7. **Significance:** paired bootstrap (as B4) and multiple seeds.
8. **Cost:** latency, GPU memory and tokens per review, since "small beats large" is partly a cost claim.

---

## 9. Known failure modes

| Failure | Symptom | Mitigation | Source |
|---|---|---|---|
| Label noise in commit-mined data | Inflated scores; models learn surrounding refactors | Use PrimeVul/CleanVul/TitanVul-style cleaning; manual audit sample | PrimeVul, CleanVul |
| Self-test inflation | 68% F1 on BigVul → 3% on PrimeVul for a 7B model | OOD + paired tests only | PrimeVul, BenchVul |
| Interprocedural ceiling | Paired accuracy stuck near chance | Context tools; abstention | B3, B8 |
| Reward hacking | Right label, wrong reasoning; false negatives grow | Root-cause/evidence rewards; format gates; twin batches | B2, B5, B6 |
| Teacher error carry-over | Student repeats plausible but wrong explanations | Label-filtered traces; flawed-reasoning negatives | B1, M2 |
| OPD failure | No gain or collapse | SFT cold start; teacher-aligned prompts; monitor overlap | M7, M8 |
| Static analysers as ground truth | Very low recall (cppcheck right on ~2% of pairs) | Use CVE fixes / execution as truth; SAST only as features | B3 |
| Scarce Python/JS vulnerable samples | Overfitting to few CWEs | Mine MoreFixes; add SecCodePLT; targeted synthesis only for coverage | B10 |
| Over-long reasoning | Latency, truncation | Summarised traces (B2); length penalties | B2, M8 |

---

## 10. Model choices as of December 2026

| Role | Candidate | Why | Caveat | Link |
|---|---|---|---|---|
| Student (≤10B) | **Qwen3.5-9B** / **Qwen3.5-4B** | Apache 2.0; top of their size classes on Artificial Analysis; 4B is CT0's base | Multimodal hybrid (Gated DeltaNet) architecture; needs transformers ≥ 5.2 | [HF 9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [AA](https://artificialanalysis.ai/articles/qwen3-5-small-models) |
| Student (simple tooling) | Qwen3-8B / Qwen3-4B | Text-only, standard transformer, well supported | Older generation | [Qwen3 report](https://arxiv.org/abs/2505.09388) |
| Student (code-native) | Qwen2.5-Coder 1.5B / 7B | Base of R2Vul, VulAgentRL; direct comparability | Older | — |
| Student (tiny agent) | Granite 4.0 350M–3B | Antares shows ≤3B agentic localisation | — | [C8] |
| Same-family teacher (logits) | Qwen3.5-27B, Qwen3-32B | Shares tokenizer with student → logit KD and OPD possible | Needs ~60 GB+ GPU or offline top-k logit caching | — |
| Trace teacher (text) | gpt-oss-120b (Antares), DeepSeek-R1 / QwQ-32B (VulnLLM-R), newest open coders (Qwen4-35B-A3B, DeepSeek V4.1 Flash) | Open weights, strong reasoning, no ToS barrier | Verify licence per model | — |
| Baselines to beat | VulnLLM-R-7B, R2Vul-1.5B, CodeQL, Semgrep, a frontier model with the same scaffold | Required for a credible "beats large models" claim | — | §4 |

---

## 11. Open gaps in the literature

Observed from the sources above. These are public gaps, not our solutions.
1. **Python/JavaScript** small-model VD with explanations and fixes: most strong results are C/C++ (B3, B4, C1, C5).
2. **Paired + OOD + context** evaluated together for small models: rare outside C/C++.
3. **Which post-training method wins for VD is contested:** preference optimisation, GRPO and on-policy distillation give conflicting results across papers (§4.3).
4. **Missing context:** the B3 replication recommends abstention plus added context instead of per-function verdicts.
5. **Fix quality:** few small-model papers verify generated patches by execution (CodeMender and AIxCC do, with large models).
6. **Cost-normalised comparisons** (accuracy per GPU-second) are rarely reported.

---

## 12. Legal, licensing, IP and responsible use

| Topic | Fact | Implication | Source |
|---|---|---|---|
| Training on Claude outputs | Anthropic lists "using Outputs as training targets" and open-ended text models among prohibited uses without written permission | Use open-weight teachers, or obtain written permission | [Support article](https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model) |
| Patent novelty, India | Absolute novelty; Section 31 grace period is narrow (specific disclosures only) | Anything novel must be filed (provisional) **before** any public disclosure: GitHub, arXiv, talks | [Intepat on Sec. 31](https://www.intepat.com/blog/grace-period-under-section-31-of-the-patents-act-in-india) |
| Patent novelty, EPO / US | EPO: no general grace period; US: 1-year grace for inventor's own disclosure | Public repo commits count as disclosure | [Wikipedia: Novelty](https://en.wikipedia.org/wiki/Novelty_(patent)) |
| Software/AI patentability, India | Section 3(k) excludes computer programs per se; CRI Guidelines 2025 require a technical contribution and detailed disclosure of data, model and training | Claims should tie to a technical effect (e.g., reduced compute, measurable detection gain on hardware) | [IP India CRI 2025](https://www.ipindia.gov.in/writereaddata/images/pdf/CRI/1.%20GUIDELINES%20FOR%20EXAMINATION%20OF%20COMPUTER%20RELATED%20INVENTIONS%20(CRIs)-%202025.pdf) |
| Related granted patent (example) | US 12443510: token-level vulnerability localisation with an encoder classifier + LLM | Prior art exists for classifier-then-LLM pipelines | [USPTO PDF](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12443510) |
| Dataset licences | Vary (MIT, CC BY 4.0, unstated) | Log licence per dataset; avoid unstated ones for release | §7 |
| Dual use | Exploit/PoC capability is offensive | Release detection and patching models; gate or omit exploit generation; follow CyberPal's responsible-use approach | [A3] |

**Repository policy:** this repo is public. Unpublished ideas, claims drafts and experiment results that could be novel stay out of it until a filing decision is made. Employment IP agreements may also govern ownership; check before filing or publishing.

---

## 13. Bibliography

**Security models and data**
- [A1a] Kassianik et al., Foundation-Sec-8B, 2025 — https://arxiv.org/abs/2504.21039
- [A1b] Weerawardhena et al., Foundation-Sec-8B-Instruct, 2025 — https://arxiv.org/abs/2508.01059
- [A1c] Foundation-Sec-8B-Reasoning, 2026 — https://arxiv.org/abs/2601.21051
- [A2] Yu et al., Primus, 2025 — https://arxiv.org/abs/2502.11191
- [A3] Levi et al., CyberPal 2.0, ICML 2026 — https://arxiv.org/abs/2510.14113
- [A4] XekRung, 2026 — https://arxiv.org/abs/2605.00072
- [A5] CT0: Cybersecurity Transformer, 2026 — https://arxiv.org/abs/2610.16550 ; CAI Dataset — https://arxiv.org/abs/2605.28146
- [A6] Minerva, 2026 — https://arxiv.org/abs/2602.00513
- [A8] ElZemity & Li, Orchestrating SLMs for malware analysis, 2026 — https://arxiv.org/abs/2607.20216

**Vulnerability detection**
- [B1] Weyssow et al., R2Vul — https://arxiv.org/abs/2504.04699
- [B2] Nie et al., VulnLLM-R — https://arxiv.org/abs/2512.07533
- [B3] Interprocedural Ceiling replication — https://huggingface.co/datasets/Euraika/VulnLLM-R-Interprocedural-Ceiling
- [B4] VulAgentRL — https://arxiv.org/abs/2607.26656
- [B5] Li, Yu, Wang, From SFT to RL — https://arxiv.org/abs/2602.14012
- [B6] VULPO — https://arxiv.org/abs/2511.11896
- [B7] Simoni et al., GRPO for VD — https://arxiv.org/abs/2507.03051
- [B8] CPRVul — https://arxiv.org/abs/2602.06751
- [B9] FineSec — https://arxiv.org/abs/2510.06645
- [B10] MVD — https://arxiv.org/abs/2412.06166
- Ding et al., PrimeVul (ICSE 2025) — https://arxiv.org/abs/2403.18624
- CleanVul — https://arxiv.org/abs/2411.17274 ; TitanVul/BenchVul — https://arxiv.org/abs/2507.21817
- Steenhoek et al., To Err is Machine — https://arxiv.org/abs/2403.17218
- He & Vechev, SVEN — https://arxiv.org/abs/2302.05319

**Agents and benchmarks**
- AIxCC — https://www.darpa.mil/news/2025/aixcc-results ; SoK — https://arxiv.org/abs/2602.07666
- CodeMender — https://deepmind.google/discover/blog/introducing-codemender-an-ai-agent-for-code-security/
- CyberGym — https://arxiv.org/abs/2506.02548 ; Cyber-Zero — https://arxiv.org/abs/2508.00910 ; Antares — https://arxiv.org/abs/2608.02407
- JitVul — https://arxiv.org/abs/2503.03586 ; ArenaJS — https://arxiv.org/abs/2512.01255 ; ALPHA — https://arxiv.org/abs/2601.01320
- Multi-vulnerability benchmark — https://arxiv.org/abs/2512.22306 ; SecCodeBench-V2 — https://arxiv.org/abs/2602.15485
- CVE-Bench — https://arxiv.org/abs/2503.17332 ; BountyBench — https://ai.stanford.edu/blog/bountybench ; Cybench — https://arxiv.org/abs/2408.08926 ; CyberSecEval — https://arxiv.org/abs/2312.04724

**Methods**
- [M1] Hinton et al., Distilling the Knowledge in a Neural Network — https://arxiv.org/abs/1503.02531
- [M2] Gudibande et al., The False Promise of Imitating Proprietary LLMs — https://arxiv.org/abs/2305.15717
- [M3] Stanford Alpaca — https://crfm.stanford.edu/2023/03/13/alpaca.html
- [M4] Mukherjee et al., Orca — https://arxiv.org/abs/2306.02707
- [M5] DeepSeek-R1 — https://arxiv.org/abs/2501.12948
- [M6] Thinking Machines, On-Policy Distillation — https://thinkingmachines.ai/blog/on-policy-distillation/
- [M7] Li et al., Rethinking On-Policy Distillation — https://arxiv.org/abs/2604.13016 ; code https://github.com/thunlp/OPD
- [M8] Demystifying On-Policy Distillation — https://arxiv.org/abs/2607.13399
- [M9] Reverse-KL Policy Distillation: Guarantees and Limits — https://arxiv.org/abs/2610.30844
- [M10] Sample-Efficient Learning from Agent Experience (forward vs reverse KL) — https://arxiv.org/abs/2607.21051
- [M11] Agarwal et al., GKD — https://arxiv.org/abs/2306.13649
- [M12] Gu et al., MiniLLM — https://arxiv.org/abs/2306.08543
- [M13] Rafailov et al., DPO — https://arxiv.org/abs/2305.18290
- [M14] Hong et al., ORPO — https://arxiv.org/abs/2403.07691
- [M15] Shao et al., DeepSeekMath (GRPO) — https://arxiv.org/abs/2402.03300
- [M16] Hu et al., LoRA — https://arxiv.org/abs/2106.09685
- [M17] Dettmers et al., QLoRA — https://arxiv.org/abs/2305.14314
- [M18] Qwen3 Technical Report — https://arxiv.org/abs/2505.09388
- [M19] Belcak et al., Small Language Models are the Future of Agentic AI — https://arxiv.org/abs/2506.02153

---

## 14. Changelog
- **2026-12-23** — First version: landscape of security SLMs, VD systems, agents, methods, datasets, benchmarks, failure modes, model choices, gaps, legal notes.
