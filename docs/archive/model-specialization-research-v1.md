# Private Cybersecurity Code Review Model: Technical Strategy

**Purpose:** Build a privately-hosted AI model for security code review  
**Audience:** Engineering leadership  
**Status:** Research complete, implementation planning

---

## Executive Summary

### The Goal
Build a model that reviews code for security vulnerabilities, explains findings, and suggests fixes. Must run locally on single GPU.

### Key Decisions

| Decision | Recommendation | Rationale |
|----------|----------------|-----------|
| Base model | **Qwen3-8B** | Best code capability + same tokenizer family for distillation |
| Training approach | **Task-specific SFT + Optional distillation** | Simpler than 3-stage; sufficient for task |
| Data | **Code vulnerability datasets, NOT ATT&CK/Fenrir** | Must match actual task |
| Estimated cost | **$300-800** | Based on similar projects |

### Why Not the Approaches in the Papers?

| Approach | Why Not Directly Applicable |
|----------|----------------------------|
| cyber-ai-distill | Wrong data (ATT&CK = attacker TTPs, Fenrir = general Q&A); untested on GPU |
| CT0 | Proprietary dataset; custom architecture; optimized for CTF, not code review |
| Foundation-Sec-8B | Llama tokenizer (can't pair with Qwen teacher); knowledge-focused, not task-focused |

---

## Part 1: Defining What We Actually Need

### 1.1 The Task

**Input:**
```
Language: Python
Code:
def get_user(request):
    user_id = request.GET.get('id')
    query = f"SELECT * FROM users WHERE id = {user_id}"
    return db.execute(query)
```

**Expected Output:**
```
Vulnerability: SQL Injection (CWE-89)
Location: Line 3, query construction
Severity: Critical

Explanation: User input from request.GET.get('id') flows directly 
into the SQL query string via f-string interpolation. An attacker 
can manipulate the 'id' parameter to inject arbitrary SQL.

Example attack: id=' OR '1'='1

Remediation: Use parameterized queries:
    query = "SELECT * FROM users WHERE id = %s"
    return db.execute(query, (user_id,))
```

### 1.2 Required Model Capabilities

| Capability | Description | Minimum Model Size |
|------------|-------------|-------------------|
| **Code parsing** | Understand syntax, identify variables, trace data flow | 3B+ |
| **Pattern recognition** | Recognize vulnerability patterns (injection, XSS, etc.) | 4B+ |
| **Cross-reference reasoning** | Trace data from input → sink across functions | 8B+ |
| **Explanation generation** | Articulate why something is vulnerable | 8B+ |
| **Fix generation** | Produce correct, idiomatic fixes | 8B+ |

**Conclusion:** We need **8B parameters minimum** for quality explanations and cross-function reasoning.

### 1.3 Why 8B, Not 4B?

CT0 (4B) results show the capacity limitation:

| Task Type | CT0 4B Performance | Implication |
|-----------|-------------------|-------------|
| Classification (System 1) | 90%+ accuracy | 4B sufficient for "is this vulnerable?" |
| Complex reasoning (System 2) | Weaker | 4B struggles with detailed explanations |
| Cybench subtasks | 21.1% (vs 7.6% base) | Good improvement, but still misses 79% |

For code review, we need both classification AND explanation. **8B provides headroom for explanation quality.**

---

## Part 2: Why Standard Approaches Don't Fit

### 2.1 Problem with cyber-ai-distill's Data

cyber-ai-distill uses:
- **Stage 1:** MITRE ATT&CK (~4,800 documents)
- **Stage 2-3:** Fenrir Q&A (~100K pairs)

**ATT&CK describes attacker techniques, not code patterns:**
```
ATT&CK example: "T1059.001 - PowerShell: Adversaries may abuse 
PowerShell commands and scripts for execution..."

What we need: "This code is vulnerable because user input flows 
into eval() without sanitization..."
```

**Fenrir is general security Q&A, not code review:**
```
Fenrir example: "Q: How do I detect Kerberoasting? 
A: Monitor for TGS ticket requests with RC4 encryption..."

What we need: "Q: Review this code for vulnerabilities. 
A: Line 15 contains SQL injection because..."
```

**Training on wrong data produces wrong capability.** The model would learn to discuss security concepts but not analyze code.

### 2.2 Problem with CT0's Approach

CT0's training used "CAI dataset" — AliasRobotics' proprietary cybersecurity trajectories collected from CTF environments.

| CT0 Training | Code Review Need |
|--------------|-----------------|
| CTF challenge solving | Real-world code patterns |
| Exploitation focus | Detection + remediation focus |
| Proprietary data (unavailable) | Need public/licensable data |

**CT0's architecture (dual-mode, pointer head) adds complexity** we don't need. Code review doesn't require 8ms classification speed.

### 2.3 Problem with Foundation-Sec-8B as Base

Foundation-Sec-8B was continued-pretrained on security TEXT (reports, docs), not CODE.

| Foundation-Sec Training | Code Review Need |
|------------------------|-----------------|
| 5.1B tokens of security text | Code + vulnerability examples |
| Threat intel, incident reports | Vulnerable/secure code pairs |
| Llama tokenizer | Qwen teacher requires Qwen tokenizer |

**More critically:** Foundation-Sec is a BASE model, not instruction-tuned. It won't follow prompts without additional SFT.

If we use Foundation-Sec, we need:
1. Add instruction tuning (SFT) anyway
2. Can't use Qwen as teacher (tokenizer mismatch)
3. Its security "knowledge" (threat intel) isn't code review capability

**Better approach:** Start with Qwen3-8B (strong code capability, instruction-tuned variants available) and add security code review capability directly.

---

## Part 3: What Data We Actually Need

### 3.1 Data Requirements for Code Review

| Data Type | Purpose | Volume Needed |
|-----------|---------|---------------|
| **Vulnerable code + labels** | Classification training | 10K-50K examples |
| **Vulnerable code + explanations** | Explanation training | 5K-20K examples |
| **Secure code examples** | Learn correct patterns | 10K-50K examples |
| **Fix pairs (vulnerable → fixed)** | Remediation training | 5K-20K examples |

### 3.2 Available Datasets

| Dataset | Contents | Size | License | Fit |
|---------|----------|------|---------|-----|
| **PrimeVul** | C/C++ vulnerabilities from real CVEs | 236K functions | Research | Good for C/C++ |
| **Big-Vul** | C/C++ vulnerability dataset | 188K functions | CC BY 4.0 | Good for C/C++ |
| **Devign** | Function-level vulnerability labels | 27K functions | MIT | Smaller, cleaner |
| **OWASP examples** | Curated vulnerability examples | ~1K | Open | High quality, small |
| **CWE examples** | Official weakness examples | ~500 | Open | Reference quality |
| **CVEfixes** | Real CVE fix commits | 5K+ | Open | Shows before/after |

**Gap:** Most datasets are C/C++. For Python/JavaScript, we need to:
1. Generate synthetic examples from templates
2. Use Claude/GPT-4 to create training pairs
3. Curate from real vulnerability disclosures

### 3.3 Data Generation Strategy

For Python/JavaScript (our target languages):

```
Step 1: Collect vulnerability patterns from CWE
        → 50 common patterns per language

Step 2: Generate vulnerable code examples (templates + variation)
        → 1,000 examples per pattern = 50,000 per language

Step 3: Generate explanations using Claude
        → Input: vulnerable code
        → Output: (vulnerability type, location, explanation, fix)
        
Step 4: Validate with static analyzers (Semgrep, Bandit)
        → Confirm vulnerability presence
        → Remove false positives from training
```

**Cost estimate for data generation:**
- 100K examples × ~500 tokens/example × $0.003/1K tokens (Claude) = ~$150
- Plus validation and curation time

---

## Part 4: The Right Training Pipeline

### 4.1 Pipeline Design Principles

**Principle 1: Each stage must be necessary**
Don't add stages just because papers have them. Each stage should solve a specific problem.

**Principle 2: Data must match task**
Training on ATT&CK doesn't teach code review. Training on code vulnerabilities does.

**Principle 3: Simpler is better**
3-stage with LoRA merges has more failure points than 2-stage or 1-stage.

**Principle 4: Validate before adding complexity**
Try SFT alone first. Add distillation only if quality is insufficient.

### 4.2 Recommended Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│  Stage 0: BASE MODEL SELECTION                                  │
│                                                                 │
│  Choice: Qwen3-8B-Instruct                                      │
│                                                                 │
│  Rationale:                                                     │
│  - Already instruction-tuned (follows prompts)                  │
│  - Strong code understanding (trained on code corpora)          │
│  - Same tokenizer family as larger Qwen models (for distillation)│
│  - Apache 2.0 license                                           │
│  - 8B provides capacity for explanations                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Stage 1: TASK-SPECIFIC SUPERVISED FINE-TUNING                  │
│                                                                 │
│  Data: Code vulnerability examples with structured output       │
│        - Input: code snippet + language + context               │
│        - Output: vulnerability type, location, explanation, fix │
│                                                                 │
│  Method: LoRA fine-tuning (rank 16-32)                          │
│  Loss: Cross-entropy on output tokens                           │
│  Volume: 20K-50K examples                                       │
│                                                                 │
│  Why this stage:                                                │
│  - Teaches the specific task format                             │
│  - Adapts general code understanding to security focus          │
│  - Most direct path from base capability to target task         │
│                                                                 │
│  Expected outcome: Model can identify vulnerabilities and       │
│  produce explanations, but quality may be inconsistent          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  CHECKPOINT: EVALUATE BEFORE PROCEEDING                         │
│                                                                 │
│  Metrics:                                                       │
│  - Vulnerability detection accuracy (vs. static analyzer truth) │
│  - Explanation quality (human evaluation on sample)             │
│  - Fix correctness (does suggested fix compile and resolve?)    │
│                                                                 │
│  Decision:                                                      │
│  - If quality is acceptable → Deploy                            │
│  - If detection is weak → More/better training data             │
│  - If explanations are weak → Add Stage 2 (distillation)        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼ (only if needed)
┌─────────────────────────────────────────────────────────────────┐
│  Stage 2: DISTILLATION FOR EXPLANATION QUALITY (OPTIONAL)       │
│                                                                 │
│  When to use: Explanation quality from Stage 1 is insufficient  │
│                                                                 │
│  Teacher: Qwen3-72B (same tokenizer, open weights, full logits) │
│                                                                 │
│  Method: Knowledge distillation on explanation tokens           │
│  Loss: α × CE(student, reference) + β × KL(teacher || student)  │
│        where α=0.5, β=0.5                                       │
│                                                                 │
│  Why forward KL (teacher || student):                           │
│  - Student tries to cover all teacher's probability mass        │
│  - Appropriate when learning explanatory style                  │
│  - Reverse KL would make student too conservative               │
│                                                                 │
│  Data: Same as Stage 1 (teacher provides soft labels)           │
│                                                                 │
│  Expected outcome: Better explanation fluency and completeness  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼ (only if needed)
┌─────────────────────────────────────────────────────────────────┐
│  Stage 3: ON-POLICY REFINEMENT (OPTIONAL)                       │
│                                                                 │
│  When to use: Model makes systematic errors on specific cases   │
│                                                                 │
│  Method: Student generates, teacher scores, student learns      │
│  Loss: KL(student || teacher) — reverse KL                      │
│                                                                 │
│  Why reverse KL here:                                           │
│  - Mode-seeking: student commits to high-probability outputs    │
│  - Prevents hedging and vague answers                           │
│  - Appropriate for fixing specific error patterns               │
│                                                                 │
│  Data: Prompts where Stage 1-2 model performs poorly            │
│                                                                 │
│  Expected outcome: Fewer systematic errors on edge cases        │
└─────────────────────────────────────────────────────────────────┘
```

### 4.3 Why This Order?

| Transition | Rationale |
|------------|-----------|
| Base → Stage 1 | Can't refine what doesn't exist. Must first teach the task. |
| Stage 1 → Evaluate | Don't add complexity unless needed. SFT alone may be sufficient. |
| Stage 1 → Stage 2 | Distillation improves QUALITY of existing capability, doesn't add new capability. |
| Stage 2 → Stage 3 | On-policy fixes SPECIFIC errors. Need to identify error patterns first. |

### 4.4 Why NOT 3-Stage by Default?

cyber-ai-distill and CT0 use multi-stage because:
- They're building general security assistants (broader task)
- Their stage 1 adds domain KNOWLEDGE (ATT&CK)
- Our base already has code knowledge; we need task CAPABILITY

**For task-specific fine-tuning on a capable base, 1 stage often suffices.**

Evidence: Most successful task-specific models (CodeLlama, WizardCoder) use:
1. Base model with capability
2. Task-specific SFT
3. Done

Distillation and on-policy are refinements for when SFT isn't enough.

---

## Part 5: Technical Specifications

### 5.1 Base Model Details

**Choice: Qwen3-8B-Instruct**

| Property | Value | Rationale |
|----------|-------|-----------|
| Parameters | 8B | Sufficient for explanation quality |
| Context length | 32K | Handles long code files |
| Architecture | Standard transformer | No special kernels needed |
| Tokenizer | Qwen tokenizer | Compatible with Qwen-72B teacher |
| License | Apache 2.0 | Full commercial use |
| VRAM (fp16) | ~16GB | Fits single GPU |
| VRAM (int4) | ~5GB | Fits consumer GPU |

### 5.2 Training Configuration

**Stage 1: SFT**

```python
# LoRA configuration
lora_config = LoraConfig(
    r=32,                      # Rank — higher for 8B model
    lora_alpha=64,             # Alpha = 2 × rank
    lora_dropout=0.05,
    target_modules=[           # All linear layers
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    task_type="CAUSAL_LM"
)

# Training arguments
training_args = TrainingArguments(
    learning_rate=2e-4,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    warmup_ratio=0.05,
    lr_scheduler_type="cosine",
    bf16=True,                 # or fp16 on older GPUs
    max_grad_norm=1.0
)
```

**Stage 2: Distillation (if needed)**

```python
# Loss function
def distillation_loss(student_logits, teacher_logits, labels, alpha=0.5, beta=0.5, T=1.0):
    # Cross-entropy on reference answer
    ce_loss = F.cross_entropy(student_logits, labels)
    
    # Forward KL: teacher || student
    student_probs = F.log_softmax(student_logits / T, dim=-1)
    teacher_probs = F.softmax(teacher_logits / T, dim=-1)
    kl_loss = F.kl_div(student_probs, teacher_probs, reduction='batchmean') * T * T
    
    return alpha * ce_loss + beta * kl_loss

# Lower learning rate for distillation
learning_rate = 5e-5  # 4× lower than SFT
```

### 5.3 Data Format

**Training example format:**

```json
{
  "instruction": "Review the following Python code for security vulnerabilities.",
  "input": "def login(user, pw):\n    query = f\"SELECT * FROM users WHERE name='{user}' AND pass='{pw}'\"\n    return db.execute(query)",
  "output": {
    "has_vulnerability": true,
    "vulnerabilities": [
      {
        "type": "SQL Injection",
        "cwe": "CWE-89",
        "severity": "Critical",
        "location": "line 2",
        "description": "User input 'user' and 'pw' are directly interpolated into SQL query using f-string, allowing attacker to inject arbitrary SQL.",
        "exploit_example": "user: admin'-- , pw: anything",
        "fix": "Use parameterized query: db.execute(\"SELECT * FROM users WHERE name=? AND pass=?\", (user, pw))"
      }
    ]
  }
}
```

### 5.4 Evaluation Metrics

| Metric | How to Measure | Target |
|--------|---------------|--------|
| **Detection precision** | TP / (TP + FP) vs. static analyzer ground truth | >85% |
| **Detection recall** | TP / (TP + FN) vs. static analyzer ground truth | >80% |
| **CWE classification** | Correct CWE ID when vulnerability detected | >70% |
| **Location accuracy** | Correct line/function identified | >75% |
| **Fix correctness** | Suggested fix compiles and resolves vulnerability | >60% |
| **Explanation quality** | Human rating (1-5 scale) on sample | >3.5 |

---

## Part 6: Risk Analysis

### 6.1 Technical Risks

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| 8B model insufficient for complex reasoning | Low | High | Evaluate on hard cases early; upgrade to 14B if needed |
| Training data quality issues | Medium | High | Validate with static analyzers; human review sample |
| Overfitting to training patterns | Medium | Medium | Diverse training data; held-out test set |
| Distillation doesn't improve quality | Low | Low | Only add if SFT insufficient; can skip |

### 6.2 Data Risks

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| Generated data has errors | Medium | High | Validate with multiple static analyzers |
| Copyright issues with CVE code | Low | Medium | Use only permissively licensed sources |
| Data doesn't cover target languages | Medium | High | Focus generation on Python/JS specifically |

### 6.3 Deployment Risks

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| False positives annoy users | High | Medium | Tune for precision; allow confidence threshold |
| False negatives miss real vulnerabilities | Medium | High | Don't position as replacement for static analyzers |
| Model suggests insecure fixes | Low | Critical | Validate fix suggestions; warn users to verify |

---

## Part 7: Cost and Timeline

### 7.1 Compute Costs

| Phase | GPU-Hours | Cost @ $2/hr | Notes |
|-------|-----------|--------------|-------|
| Data generation (Claude API) | — | $150-300 | 100K examples |
| Stage 1 SFT | 50-100 | $100-200 | 8B model, 50K examples, 3 epochs |
| Evaluation | 10-20 | $20-40 | Inference on test sets |
| Stage 2 distillation (if needed) | 50-100 | $100-200 | 72B teacher adds overhead |
| Iteration/debugging | 50 | $100 | Contingency |
| **Total** | **160-320** | **$470-840** | |

### 7.2 Timeline

| Week | Activity | Deliverable |
|------|----------|-------------|
| 1-2 | Data collection and generation | 50K training examples |
| 3 | Validation with static analyzers | Cleaned dataset |
| 4-5 | Stage 1 SFT training | Fine-tuned model v1 |
| 6 | Evaluation and analysis | Performance report |
| 7-8 | Stage 2 distillation (if needed) | Improved model v2 |
| 9 | Final evaluation | Test set results |
| 10 | Deployment preparation | Quantized, packaged model |

**Total: 10 weeks to production-ready model**

---

## Part 8: Open Questions for Discussion

### 8.1 Base Model

**Q: Qwen3-8B vs Qwen3-8B-Instruct?**
- Instruct: Already follows prompts; may have unwanted behaviors
- Base: Clean slate; needs more SFT data for instruction following
- **Recommendation:** Start with Instruct, adjust if behaviors are problematic

**Q: Consider Qwen3-14B?**
- Pro: More capacity for complex reasoning
- Con: Higher VRAM (28GB fp16), slower inference
- **Recommendation:** Start with 8B; upgrade if evaluation shows reasoning gaps

### 8.2 Data

**Q: Generate data with Claude vs. collect from existing sources?**
- Claude: Consistent quality, controllable format, expensive at scale
- Existing: Free, variable quality, may not match our format
- **Recommendation:** Hybrid — use existing for detection, Claude for explanations

**Q: How much data is enough?**
- Minimum: 10K examples (may underfit)
- Target: 50K examples (good coverage)
- More: 100K+ (diminishing returns)
- **Recommendation:** Start with 20K, expand if quality is insufficient

### 8.3 Pipeline

**Q: Why not just use Claude/GPT-4 directly?**
- Cost: ~$0.01-0.10 per review vs. ~$0.001 for local model
- Privacy: Can't send proprietary code to external API
- Latency: API calls slower than local inference
- **Recommendation:** Local model for routine review; API for complex cases

**Q: Should we include on-policy distillation (Stage 3)?**
- Pro: Fixes systematic errors
- Con: Adds complexity; requires error analysis
- **Recommendation:** Plan for it; implement only if Stage 1-2 insufficient

---

## Summary: Key Decisions

| Decision | Choice | Confidence | Rationale |
|----------|--------|------------|-----------|
| Training approach | Task-specific SFT (not 3-stage) | High | Simpler; matches successful models |
| Base model | Qwen3-8B-Instruct | High | Code capability + tokenizer compatibility |
| Data | Generated code vulnerabilities | High | ATT&CK/Fenrir wrong for task |
| Distillation | Optional, based on eval | Medium | May not be needed after good SFT |
| Teacher | Qwen3-72B (if distillation used) | High | Same family, full logit access |

---

## Appendix A: Comparison with Other Approaches

| Approach | What They Did | Why Not Directly Applicable |
|----------|--------------|----------------------------|
| **cyber-ai-distill** | 3-stage: ATT&CK → Fenrir → on-policy | Wrong data for code review; untested |
| **CT0** | 2-phase OPD on proprietary CTF data | Data unavailable; CTF ≠ code review |
| **Foundation-Sec** | Continued pretraining on security text | Knowledge, not task capability; tokenizer mismatch |
| **CodeLlama** | Code SFT + infilling | Good base approach; we add security focus |
| **WizardCoder** | Evol-Instruct for code | Shows SFT alone can work well |

## Appendix B: Why Each Stage Exists (Or Doesn't)

| Stage | cyber-ai-distill | Our Pipeline | Difference |
|-------|-----------------|--------------|------------|
| Domain pretraining | ATT&CK text (1B tokens) | **Skip** | Qwen3 already knows code; ATT&CK wrong domain |
| Knowledge distillation | Forward KL on domain text | **Skip** | Not adding domain knowledge |
| Task SFT | Fenrir Q&A | **Code vulnerability examples** | Different task entirely |
| Answer distillation | KL on answer tokens | **Optional Stage 2** | Only if explanation quality insufficient |
| On-policy | Reverse KL on rollouts | **Optional Stage 3** | Only if systematic errors identified |

**Key insight:** cyber-ai-distill builds a general security assistant. We're building a code review tool. Different task = different pipeline.
