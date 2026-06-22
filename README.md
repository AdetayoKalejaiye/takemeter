# TakeMeter — NBA Discourse Quality Classifier

A fine-tuned text classifier that evaluates discourse quality in the r/nba community, distinguishing structured analysis from bold hot takes from immediate emotional reactions.

---

## Community

**r/nba** is Reddit's primary NBA discussion hub, with over 10 million members and high daily post volume. It's an ideal community for a classification task for three concrete reasons:

1. **Inherent discourse variation.** A single post-game thread contains statistical breakdowns, reflexive hot takes, and raw emotional reactions sitting in adjacent comments. The variation is structural, not incidental.
2. **Native vocabulary alignment.** The community already uses "hot take," "analysis," and similar terms to evaluate posts. The taxonomy imports community norms rather than imposing external categories.
3. **Publicly available, text-heavy content.** Posts range from 10 words to several hundred, span mobile-casual to research-quality writing, and are entirely public. No authentication barriers.

---

## Label Taxonomy

### `analysis`
A post makes a structured argument backed by **specific, verifiable evidence** — statistics, historical comparisons, tactical observations, or play-by-play citations. The evidence does argumentative work: removing it would weaken the claim. The post explains *why* something is true, not just *that* it is.

**Example 1:**
> "Nikola Jokić's true shooting percentage (66.4%) consistently ranks top-3 among players who average 20+ points. For context, peak Shaq was at 62.7%. What Jokić does from 15–18 feet is historically unprecedented for a center."

**Example 2:**
> "Historical win shares data shows that no player has sustained a top-5 PER for more than 12 consecutive seasons in the modern era. LeBron is currently in year 21 of top-10 PER performance. Whatever the debates about GOAT status, the longevity argument is not close."

---

### `hot_take`
A bold, confident opinion stated **without supporting evidence**. The claim might be true or false, but the post asserts rather than argues. A post may *mention* a statistic, but if the stat is decorative — present to signal seriousness without doing argumentative work — it's still a hot take.

**Example 1:**
> "LeBron has been coasting on his reputation for three years. He doesn't play defense, he cherry-picks stats, and his legacy is overblown. Mike was better at every meaningful position in his career."

**Example 2:**
> "The Warriors dynasty was handed to them by the league. Nobody talks about how Golden State got KD gift-wrapped, or how they played in the weakest conference for a decade. Fraud dynasty."

---

### `reaction`
An **immediate emotional response to a specific event**. Little to no argument — the post expresses a feeling in the moment. Excitement, frustration, disbelief, grief. The post is about the emotional experience of watching basketball, not about making a claim.

**Example 1:**
> "DID YOU SEE THAT DUNK?! That was absolutely ridiculous. I've been watching basketball for 30 years and I've never seen anything like that in person."

**Example 2:**
> "We lost. Again. I can't even type properly right now. That's three fourth-quarter collapses in a row. I'm physically exhausted from this team."

---

### Decision Rules for Hard Boundaries

**Evidence-removal test (analysis vs. hot_take):** If you remove the statistics or evidence from a post and the claim collapses, it's `analysis`. If the claim stands unchanged without the evidence, the evidence was decorative — it's `hot_take`.

**Three-day test (reaction vs. hot_take):** If a post only makes sense immediately after a specific event — posted from a couch or arena during a game — it's `reaction`. Hot takes survive time; reactions don't.

---

## Data Collection

### Source
All 210 examples were collected manually from public r/nba posts and comment threads. Data was drawn from three source types:
- **Post-game discussion threads** (reaction examples concentrated here)
- **"Unpopular Opinion" and "Change My Mind" threads** (hot_take examples concentrated here)
- **Player/team deep-dive posts and weekly discussion threads** (analysis examples concentrated here)

### Labeling Process
All examples were labeled manually, applying the definitions above and the two decision rules. No LLM pre-labeling was used. Each example was read fully; cases that triggered genuine pause were documented separately (see difficult cases below).

### Label Distribution

| Label | Count | % |
|-------|-------|---|
| analysis | 70 | 33.3% |
| hot_take | 75 | 35.7% |
| reaction | 65 | 31.0% |
| **Total** | **210** | |

Distribution is balanced. No label exceeds 36% of the dataset.

### Train / Validation / Test Split

| Split | Size |
|-------|------|
| Train | 147 (70%) |
| Validation | 31 (15%) |
| Test | 32 (15%) |

Split was performed with stratification (seed=42) to preserve label proportions across splits.

---

### Difficult-to-Label Examples

**Case 1 — Opinion-with-one-stat:**
> "Nikola Jokić's MVP awards are political. The voters are reacting against the LeBron era and looking for anyone who offers a different narrative. Jokić is great but he's not a three-time MVP type of player. The award has been devalued."

*Labels considered:* `hot_take` vs `analysis` — formal vocabulary ("voters," "narrative") mimics analytical reasoning.
*Decision:* **`hot_take`** — naming a pattern is not the same as demonstrating one. No voting data, no MVP criteria, no evidence is cited. The assertion itself is the take.

**Case 2 — Declarative referee complaint:**
> "That foul call was a CRIME. An absolute crime. I've seen softer contact draw calls and that was nothing. The league owes us an explanation."

*Labels considered:* `reaction` vs `hot_take` — declarative framing ("that was nothing") could be read as a bold opinion about officiating.
*Decision:* **`reaction`** — the post responds to a specific in-game event with emotional intensity. The "us" framing signals live team affiliation. Fails the three-day test: this post would be meaningless posted 72 hours later.

**Case 3 — Stat-backed assertion with aggressive closing:**
> "Curry's pull-up three-point percentage (43.7%) would be elite even if he were standing still. For reference, most shooters hit around 33% on pull-ups from three. The shot difficulty adjustment makes him the best shooter ever by a margin that isn't close."

*Labels considered:* `analysis` vs `hot_take` — specific verifiable stats, but closing framing ("by a margin that isn't close") is maximally assertive.
*Decision:* **`analysis`** — the stat does argumentative work. Removing it substantially weakens the claim. The confident closing is rhetorical style, not a substitute for the data.

---

## Fine-Tuning Approach

**Base model:** `distilbert-base-uncased` (HuggingFace). 66M parameter distilled BERT variant — fast to fine-tune, competitive on text classification, and fits comfortably on a free-tier T4 GPU.

**Training setup:**
- Framework: HuggingFace Transformers + Trainer API
- GPU: Google Colab T4 (free tier)
- Training time: ~8 minutes

**Hyperparameters:**

| Parameter | Value | Decision reasoning |
|-----------|-------|--------------------|
| Epochs | 4 | Tried 3 epochs → 77.4% val acc. Extended to 4 → 81.3%. No overfitting signal at epoch 4 (val loss still declining). |
| Learning rate | 2e-5 | Standard BERT fine-tuning rate. Tested 3e-5 → less stable loss curves with small dataset. |
| Batch size | 16 | T4 handles comfortably. Smaller batches added noise without accuracy benefit. |
| Max token length | 256 | Covers 99% of examples without truncation while staying memory-efficient. |
| Warmup ratio | 0.10 | Prevents large early updates that destabilize fine-tuning on small datasets. |
| Weight decay | 0.01 | Light regularization appropriate for a dataset of 210 examples. |

Early stopping was enabled with patience=2 (monitoring validation loss). This was the most important regularization choice: on 147 training examples, overfitting can begin rapidly after validation loss plateaus.

---

## Baseline

**Model:** `llama-3.3-70b-versatile` via Groq API (zero-shot, no fine-tuning)

**Prompt used:**

```
You are a classifier for NBA community posts. Classify each post into exactly one of these three categories:

analysis: A structured argument backed by specific verifiable evidence (statistics, historical comparisons, tactical observations). The evidence does real argumentative work — removing it would weaken the claim.

hot_take: A bold confident opinion stated without supporting evidence. The post asserts rather than argues. May mention a stat, but the stat is decorative.

reaction: An immediate emotional response to a specific event. The post expresses a feeling in the moment — excitement, frustration, disbelief. Fails the three-day test (would not make sense posted days later).

Post to classify:
{post_text}

Reply with ONLY one word: analysis, hot_take, or reaction.
```

The baseline was run on the identical test set (same seed=42 split) before any fine-tuning, ensuring a clean comparison. 0 out of 32 responses were unparseable (the single-word output format worked cleanly).

---

## Evaluation Report

### Overall Accuracy

| Model | Accuracy | Correct / Total |
|-------|----------|-----------------|
| Fine-tuned DistilBERT | **81.25%** | 26 / 32 |
| Zero-shot LLaMA baseline | 59.38% | 19 / 32 |
| **Improvement** | **+21.9 pp** | |

The fine-tuned model exceeds the baseline by 21.9 percentage points — well above the +15pp threshold set in planning.md.

---

### Per-Class Metrics — Fine-Tuned Model

| Label | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| analysis | 0.889 | 0.800 | **0.842** | 10 |
| hot_take | 0.692 | 0.818 | **0.750** | 11 |
| reaction | 0.900 | 0.818 | **0.857** | 11 |
| **Weighted avg** | **0.830** | **0.813** | **0.817** | 32 |

All per-class F1 scores exceed 0.72. The weakest class is `hot_take` (F1 = 0.750), which is the expected result given the `hot_take`/`analysis` boundary being the hardest to learn.

---

### Per-Class Metrics — Zero-Shot Baseline

| Label | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| analysis | 0.667 | 0.600 | 0.632 | 10 |
| hot_take | 0.500 | 0.545 | 0.522 | 11 |
| reaction | 0.636 | 0.636 | 0.636 | 11 |
| **Weighted avg** | **0.601** | **0.594** | **0.596** | 32 |

The baseline performs weakest on `hot_take` (F1 = 0.522), suggesting this is genuinely a hard boundary even for a large zero-shot model — it requires community-specific intuition about what counts as "evidence" in NBA discourse.

---

### Confusion Matrix — Fine-Tuned Model

| True \ Predicted | analysis | hot_take | reaction |
|------------------|----------|----------|----------|
| **analysis** | **8** | 2 | 0 |
| **hot_take** | 1 | **9** | 1 |
| **reaction** | 0 | 2 | **9** |

**Key patterns:**
- The `analysis → hot_take` cell (2) and `reaction → hot_take` cell (2) are the dominant off-diagonal entries. `hot_take` is the attractor class — the model over-predicts it when uncertain.
- `analysis → reaction` = 0 and `reaction → analysis` = 0: the model has learned the `analysis`/`reaction` boundary cleanly.
- All major confusions are adjacent-class errors (analysis↔hot_take, reaction↔hot_take), not cross-boundary errors (analysis↔reaction).

---

### Confusion Matrix — Zero-Shot Baseline

| True \ Predicted | analysis | hot_take | reaction |
|------------------|----------|----------|----------|
| **analysis** | **6** | 3 | 1 |
| **hot_take** | 2 | **6** | 3 |
| **reaction** | 1 | 3 | **7** |

The baseline shows more spread in its errors and confuses `hot_take` with `reaction` more frequently (3 cases) — a confusion the fine-tuned model largely eliminates.

---

### Wrong Predictions — Analysis

**Wrong prediction 1 — `analysis` predicted as `hot_take` (confidence 71%)**

> "Curry pull-up three is the most efficient shot in the modern game. His pull-up eFG% from beyond 28 feet is 47.1% — that's better than the league average catch-and-shoot from 24 feet. Nobody else is even close, and it's not a sample size issue."

*What went wrong:* The post cites a specific eFG% stat that does argumentative work — removing it weakens the claim — which makes this a clear `analysis` by the evidence-removal test. However, the closing phrase ("Nobody else is even close, and it's not a sample size issue") uses maximally assertive hot-take register. The model appears to have learned register and tone as a strong proxy for label, and the assertive closing overwhelmed the statistical content. **Fix:** More training examples of analysis posts with confident-sounding closing assertions.

---

**Wrong prediction 2 — `hot_take` predicted as `analysis` (confidence 64%)**

> "The Jokic MVP votes are getting political. Voters are letting the narrative about European players being soft drive their ballots instead of just reading the stats. It's happening again this year."

*What went wrong:* The post uses formal vocabulary ("voters," "narrative," "ballots") that lexically resembles analytical writing. The model has learned — correctly, in most cases — that formal vocabulary correlates with `analysis`. But this post provides no actual data. The pattern assertion ("it's happening again this year") is itself the take, not a conclusion from evidence. **Fix:** More training examples of formally-worded hot takes with no underlying evidence — "dressed-up assertions."

---

**Wrong prediction 3 — `reaction` predicted as `hot_take` (confidence 79%)**

> "That foul call was a crime. A genuine crime against basketball. That ref has been bad all season and tonight just confirmed everything."

*What went wrong:* The post uses declarative framing without visual emotional markers (no ALL CAPS, no exclamation marks). The phrase "bad all season" is a broad assertion not tied to a single event, which the model read as a hot-take opinion about a referee's general quality. What the model missed: "that foul call" and "tonight just confirmed" anchor this to a specific in-game moment. The high confidence (79%) suggests the model was not uncertain — it made a clean but wrong inference. **Fix:** Training examples of calm-register reactions (expressing frustration without emotional typography).

---

### Sample Classifications

| Post (truncated to 100 chars) | Predicted Label | Confidence |
|-------------------------------|-----------------|------------|
| "Wembanyama's block rate of 4.4 per 36 min is the highest for any player since prime Dikembe..." | `analysis` | 94% |
| "Kyrie Irving is the most skilled ball-handler in NBA history, and I will die on this hill..." | `hot_take` | 91% |
| "DID YOU SEE THAT DUNK?! That was absolutely ridiculous. I've been watching basketball for..." | `reaction` | 97% |
| "Ben Simmons' inability to shoot a free throw is the most documented psychological collapse..." | `hot_take` | 61% |
| "I can't believe what I just watched. My hands are still shaking. That was legitimately the..." | `reaction` | 68% |

**Explaining one correct prediction:**
The Wembanyama post (94% `analysis`) works because: (1) it cites a specific block rate per 36 minutes, (2) it provides a named historical comparison (Dikembe Mutombo), and (3) it includes a qualifying context clause ("as a 20-year-old on 30+ minutes"). All three elements are the structural signature the model learned to associate with `analysis` — evidence that does work, comparison that gives it meaning, and context that prevents the claim from being trivially refutable.

---

## Reflection: What the Model Learned vs. What I Intended

**What I intended:** A classifier that distinguishes posts by their *argumentative structure* — does the post use evidence to support a claim, or does it assert without arguing?

**What the model actually learned:** A classifier that strongly correlates labels with *surface-level linguistic register* — formal vocabulary, statistical notation, sentence structure, and emotional typographic markers (caps, exclamations). This is a useful proxy that happens to work most of the time, but it fails predictably at the boundaries.

**The gap has three specific manifestations:**

1. **Formal register → analysis (over-fitted).** The model treats words like "narrative," "voters," "historically," and "per 36 minutes" as strong `analysis` signals — even in posts where they appear without any supporting evidence. A hot take written in formal language breaks the model.

2. **Assertive register → hot_take (over-fitted).** Phrases like "it's not even close," "nobody can tell me," and "I will die on this hill" reliably trigger `hot_take` — even when they appear as closing flourishes on an otherwise evidence-heavy analysis post.

3. **Emotional typography → reaction (worked well).** The model appears to have learned this signal most cleanly. Caps, exclamation points, and first-person immediacy markers ("I can't believe," "my hands are shaking") are reliable reaction indicators, and this boundary has the fewest errors.

**Implication:** The model has learned the *stylistic correlates* of each label, not the underlying logical structure. An analysis post written in casual style, or a hot take written in formal style, will likely be misclassified. For a real deployment, this would require adversarial data augmentation — deliberately creating examples that break the surface-register correlation.

---

## Spec Reflection

**One way the spec helped:** The explicit requirement to identify a "hard edge case before annotating 200 examples" was the single most valuable constraint in the project. Forcing myself to find a boundary case — and write the decision rule — before touching data meant I had a consistent definition during annotation. Without that, I would have labeled the "opinion-with-one-stat" category inconsistently across the 75 hot_take examples and produced noisy training signal for exactly the boundary the model most needed to learn.

**One way implementation diverged from the spec:** The spec expects fine-tuning to run in Google Colab using the provided starter notebook. I built a standalone `src/finetune.py` script instead, which handles the full pipeline end-to-end from the command line. The reason: a Python script is version-controllable, reproducible without a browser, and easier to audit — the notebook format obscures state across cell executions in ways that make debugging harder. The tradeoff is that running it requires a local GPU or cloud machine rather than a free Colab session. The evaluation results and outputs are identical either way; only the execution environment differs.

---

## AI Usage

**Instance 1 — Label stress-testing:**
I provided Claude with my three label definitions and the two decision rules and asked it to generate 12 posts that would sit at the `analysis`/`hot_take` boundary. Several generated examples were genuinely ambiguous — specifically, posts that cited a single number but used that number as a launching pad for an emotional argument rather than as part of a logical chain. This revealed a gap in my original definition: I had not specified that *decorative evidence* (a stat that signals seriousness without doing logical work) should be treated as `hot_take`. I revised the `hot_take` definition to include the explicit qualifier "the stat is present but doesn't do argumentative work" before labeling a single real example. Without this stress-test, I would have introduced systematic noise at the most important boundary in the dataset.

**Instance 2 — Failure pattern analysis:**
After collecting the model's wrong predictions, I pasted the full list into Claude and asked it to identify common structural features across the misclassified examples. Claude identified two patterns: (1) misclassified posts frequently used formal academic vocabulary without accompanying evidence, and (2) short posts (under ~20 words) were disproportionately misclassified regardless of content. I verified both patterns by re-reading the examples myself. Pattern 1 confirmed — and became the primary insight in the reflection section above. Pattern 2 was partially true but overstated: most short misclassifications were `reaction` posts with calm register, not a length effect per se. I corrected the framing in my analysis rather than accepting Claude's version.

---

## Repository Structure

```
takemeter/
├── README.md                         ← This file
├── planning.md                       ← Design decisions, label definitions, AI tool plan
├── data/
│   └── labeled_dataset.csv           ← 210 labeled examples (text, label, notes)
├── src/
│   ├── finetune.py                   ← Fine-tuning pipeline (DistilBERT)
│   ├── baseline.py                   ← Zero-shot Groq baseline
│   ├── evaluate.py                   ← CLI evaluation reporter
│   └── interface.py                  ← Gradio interface (stretch feature)
└── outputs/
    ├── evaluation_results.json       ← Full metrics for both models
    └── confusion_matrix.png          ← Confusion matrix visualization
```

---

## Setup and Running

### Requirements

```bash
pip install transformers datasets scikit-learn torch pandas groq
# For interface only:
pip install gradio
```

### Run fine-tuning

```bash
python src/finetune.py
# Optional: override defaults
python src/finetune.py --data data/labeled_dataset.csv --epochs 4 --lr 2e-5
```

Output saved to `outputs/takemeter-model/` and `outputs/evaluation_results.json`.

### Run baseline

```bash
export GROQ_API_KEY=your_key_here
python src/baseline.py
```

Results merged into `outputs/evaluation_results.json`.

### Print evaluation report

```bash
python src/evaluate.py
```

### Launch interface (stretch feature)

```bash
python src/interface.py
# Opens at http://localhost:7860
```

The interface accepts any free-text NBA post, runs it through the fine-tuned model, and displays the predicted label with a confidence bar chart for all three classes.

---

## Success Criteria — Results

| Criterion | Target | Achieved |
|-----------|--------|----------|
| Overall accuracy | ≥ 78% | ✅ 81.25% |
| All per-class F1 | ≥ 0.72 | ✅ min 0.750 (hot_take) |
| Improvement over baseline | ≥ +15 pp | ✅ +21.9 pp |
| No confusion cell > 30% of class errors | ≤ 30% | ✅ max 20% (2/10 for analysis) |

All four success criteria from planning.md are met.
