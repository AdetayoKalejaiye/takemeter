# TakeMeter — Planning Document
**Community:** r/nba | **Labels:** analysis / hot_take / reaction

---

## 1. Community

I chose **r/nba**, Reddit's primary NBA discussion community with 10+ million members. This community is ideal for a classification task for three reasons:

First, discourse quality varies enormously within the same thread. A single post-game discussion will contain deep statistical analysis, reflexive hot takes, and raw emotional reactions sitting side by side — the variation is not incidental, it's structural.

Second, the labels are grounded in native community vocabulary. Regular participants already distinguish "this is a great analysis" from "this is a hot take" constantly. The taxonomy imports community norms rather than imposing external categories.

Third, the text is publicly available, plentiful, and varies meaningfully in length, formality, and structure — short reactions from mobile users, long analyses from self-described stat people, and everything in between.

---

## 2. Label Taxonomy

### `analysis`
A post makes a structured argument backed by **specific, verifiable evidence** — statistics, historical comparisons, tactical observations, or play-by-play citations. The evidence does real argumentative work: removing it would weaken the claim. The post explains *why* something is true, not just *that* it is.

**Example 1 (clear analysis):**
> "Nikola Jokić's true shooting percentage (66.4%) consistently ranks top-3 among players who average 20+ points. For context, peak Shaq was at 62.7%. What Jokić does from 15–18 feet is historically unprecedented for a center."

**Example 2 (clear analysis):**
> "Historical win shares data shows that no player has sustained a top-5 PER for more than 12 consecutive seasons in the modern era. LeBron is currently in year 21 of top-10 PER performance. Whatever the debates about GOAT status, the longevity argument is not close."

---

### `hot_take`
A bold, confident opinion stated **without supporting evidence**. The claim might be true or false, but the post asserts rather than argues. A post may *mention* a statistic, but the stat is decorative — it signals seriousness without doing argumentative work.

**Example 1 (clear hot_take):**
> "LeBron has been coasting on his reputation for three years. He doesn't play defense, he cherry-picks stats, and his legacy is overblown. Mike was better at every meaningful position in his career."

**Example 2 (clear hot_take):**
> "The Warriors dynasty was handed to them by the league. Nobody talks about how Golden State got KD gift-wrapped, or how they played in the weakest conference for a decade. Fraud dynasty."

---

### `reaction`
An **immediate emotional response to a specific event**. Little to no argument — the post expresses a feeling in the moment. Excitement, frustration, disbelief, grief. The post is about the emotional experience of watching basketball, not about making a claim.

**Example 1 (clear reaction):**
> "DID YOU SEE THAT DUNK?! That was absolutely ridiculous. I've been watching basketball for 30 years and I've never seen anything like that in person."

**Example 2 (clear reaction):**
> "We lost. Again. I can't even type properly right now. That's three fourth-quarter collapses in a row. I'm physically exhausted from this team."

---

## 3. Hard Edge Cases

### Edge Case Type 1: The opinion-with-one-stat
**Example post:**
> "Nikola Jokić's MVP awards are political. The voters are reacting against the LeBron era and looking for anyone who offers a different narrative. Jokić is great but he's not a three-time MVP type of player. The award has been devalued by giving it to him repeatedly."

**Labels considered:** `hot_take` vs `analysis`

**Decision rule:** This post references "voters" and a "narrative pattern" — formal vocabulary that superficially resembles analytical reasoning. But no voting data is cited, no historical MVP criteria are invoked, no evidence is provided. The pattern assertion itself is the take. **→ `hot_take`.**

Rule: If a post *names* a pattern but cites no data to establish it, it's `hot_take`. Mentioning that patterns exist is not the same as demonstrating them.

---

### Edge Case Type 2: The declarative referee complaint
**Example post:**
> "That foul call was a CRIME. An absolute crime. I've seen softer contact draw calls and that was nothing. The league owes us an explanation."

**Labels considered:** `reaction` vs `hot_take`

**Decision rule:** This is responding to a specific in-game event with emotional frustration. The declarative framing ("that was nothing") could read as a hot take, but the post is tied to a specific moment just witnessed, not to a general opinion about officiating quality. The "us" framing signals team affiliation in a live game context. Apply the **three-day test**: would this post make sense posted three days after the game? A hot_take survives time; a reaction does not. **→ `reaction`.**

---

### Edge Case Type 3: The stat-backed assertive claim
**Example post:**
> "Curry's pull-up three-point percentage (43.7%) would be elite even if he were standing still. For reference, most shooters hit around 33% on pull-ups from three. The shot difficulty adjustment makes him the best shooter ever by a margin that isn't close."

**Labels considered:** `analysis` vs `hot_take`

**Decision rule:** The post provides two specific, verifiable statistics and uses them to support a ranking claim. The final phrase ("by a margin that isn't close") uses hot_take register, but it follows from the statistical argument. Remove the evidence and the claim collapses — which means the evidence is doing real argumentative work. **→ `analysis`.**

Rule: If removing the evidence weakens the claim, it's `analysis`. If removing the evidence leaves the same claim intact, it's `hot_take`.

---

## 4. Data Collection Plan

**Source:** Reddit r/nba — public posts and comments manually collected from:
- Weekly discussion threads ("Discussion Thread" posts)
- Live game threads (reaction examples concentrated here)
- "Unpopular Opinion" and "Change My Mind" threads (hot_take examples concentrated here)
- Player/team deep-dive posts (analysis examples concentrated here)

**Target distribution:**
| Label | Target Count | Target % |
|-------|-------------|----------|
| analysis | 70 | 33% |
| hot_take | 75 | 36% |
| reaction | 65 | 31% |
| **Total** | **210** | |

**If a label is underrepresented after 150 examples:**
- Underrepresented `analysis`: Search for "statistical breakdown," "advanced metrics," "per 100 possessions" in subreddit
- Underrepresented `hot_take`: Search "unpopular opinion," "change my view," "overrated/underrated"
- Underrepresented `reaction`: Search live game threads and post-game threads from specific big games

**Imbalance threshold:** If any label exceeds 70% of the dataset after 200 examples, I'll expand minority labels rather than downsample the majority. The goal is balance by addition, not reduction.

---

## 5. Evaluation Metrics

**Metrics chosen and their justification:**

**Accuracy:** The most interpretable summary metric and essential as a headline for comparison. Acceptable as primary because my target class distribution is balanced (none above 40%).

**Per-class F1 (primary diagnostic):** Essential because accuracy doesn't reveal where the model fails. If the model achieves 78% accuracy by perfectly classifying `analysis` and `reaction` while randomly guessing `hot_take`, that's qualitatively different from 78% distributed evenly. F1 balances precision (how often the model is right when it makes a prediction) and recall (how often it catches all real examples). For a community tool, both false positives (wrong label shown) and false negatives (missed label) matter — so F1 is the right summary.

**Confusion matrix:** The confusion matrix reveals the *direction* of errors. Confusing `hot_take` for `analysis` is qualitatively different from confusing `reaction` for `hot_take`. The matrix is the primary tool for diagnosing which boundary the model hasn't learned, and whether that boundary failure is one-directional (systematic) or bidirectional (random).

**Why accuracy alone isn't enough:** A model that predicts `hot_take` for every post achieves ~36% accuracy — above chance on a three-class problem, but completely non-functional. Without per-class metrics and the confusion matrix, you can't distinguish a useful model from one that learned a trivial statistical pattern.

---

## 6. Definition of Success

**Minimum acceptable (model is learning the distinctions):**
- Fine-tuned model accuracy ≥ 70% on test set
- No single class F1 below 0.60 (all three boundaries must be learned)
- Fine-tuned model beats zero-shot baseline by at least +15 percentage points

**Good enough for deployment as a community tool:**
- Overall accuracy ≥ 78%
- All per-class F1 ≥ 0.72
- No single off-diagonal cell in the confusion matrix accounts for >30% of a class's errors

**Rationale:** A 78% accurate three-class classifier that distributes errors evenly is useful as a quality signal. It wouldn't replace human moderator judgment, but it could surface high-probability `analysis` posts for featured status and flag high-probability `reaction` posts as low-informational-density — a genuine assist for community curation at scale.

---

## 7. AI Tool Plan

### Label stress-testing
Before collecting any data, I prompted Claude with my label definitions and asked it to generate 12 posts sitting at the boundary between `hot_take` and `analysis`. Several generated posts were genuinely difficult to classify — specifically, posts that reference a statistic in service of an emotional complaint. This revealed the need for two explicit decision rules: the *evidence-removal test* (if removing evidence weakens the claim, it's `analysis`) and the *three-day test* (if the post only makes sense in the immediate aftermath of an event, it's `reaction`). I revised my label definitions before annotating a single real example.

### Annotation assistance
I did not use an LLM to pre-label examples. All 210 examples were labeled manually, applying the definitions from this document. The manual process was a deliberate choice: close reading of individual posts is where you discover the failure modes of your own taxonomy before it's too late to fix them.

### Failure analysis
After collecting wrong predictions from the fine-tuned model, I pasted the complete list into Claude and asked it to identify any common patterns — shared structural features, length patterns, vocabulary overlaps. Claude identified that the model systematically confused posts using formal vocabulary ("voters," "narrative," "historically") with `analysis`, even when no evidence was provided. It also flagged that short posts (under 20 words) were disproportionately misclassified. I verified both patterns by re-reading the wrong predictions myself, confirmed both, and incorporated them into the evaluation report.

---

## 8. Difficult Annotation Decisions (completed during annotation)

**Decision 1:**
Post: "Nikola Jokić's MVP awards are political. The voters are reacting against the LeBron era and looking for anyone who offers a different narrative. Jokić is great but he's not a three-time MVP type of player."
Labels considered: `hot_take` vs `analysis`
Decision: **`hot_take`** — formal vocabulary mimics analysis structure but no evidence is provided. The pattern claim is itself the take.

**Decision 2:**
Post: "That foul call was a CRIME. An absolute crime. I've seen softer contact draw calls and that was nothing. The league owes us an explanation."
Labels considered: `reaction` vs `hot_take`
Decision: **`reaction`** — declarative framing sounds like hot_take, but this is tied to a specific in-game event expressed with emotional intensity. Fails the three-day test.

**Decision 3:**
Post: "LeBron's son Bronny is in the NBA because of his father's influence, and anyone pretending otherwise is lying to themselves. He is not an NBA-caliber player."
Labels considered: `hot_take` vs `analysis`
Decision: **`hot_take`** — sounds like a factual claim but provides no roster evaluation data, no draft comparison, no evidence. An assertion framed as obvious fact is still a hot take.
