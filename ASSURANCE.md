# Release decision and evaluation protocol

**Hold deployment.** This branch provides engineering controls and a reproducible evaluation. The candidate regressed, the judge missed unsupported claims, and the user-facing service has no live traffic study. No model has been approved for production.

## Paired local run

[Cases](cases.json) · [raw run](results/local/run.json) · [summary](results/local/summary.json) · [blinded review](results/local/blind.json) · [repair trial](results/local/repair.json)

Two fictional one-page PDFs, a generated still and a two-frame generated MP4 were indexed once. Ollama ran on a shared Windows CPU machine using Python 3.12, rcb-lfm25-instruct (6ddfcbe3ceeb) for generation and gemma4:e2b (b37049369adf) for vision and judging. Model names are configurable. The run records case, asset and prompt hashes. Timing includes concurrent machine activity and model loading. A first vision attempt timed out after 120 seconds. Reducing vision context to 4096 and allowing 180 seconds per image enabled the completed run. Ingestion took 99.129 seconds. No provider invoices or hardware costs were measured.

Each question started with a fresh session. A and B alternated execution order. A required source IDs in structured evidence and checked every normalized quote. B also requested explicit citations in the prose, required the same IDs inline, checked numeric tokens against quotations and asked for refusal on conflicting sources. Terms were matched in the answer and a quote at the expected source location. Unknown cases had to return a structured abstention or have no retrieval. Parser, quote and model failures stayed in the denominator.

| Slice | A passed | B passed | Main observed failures |
| --- | ---: | ---: | --- |
| PDF | 5/7 | 0/7 | Two correct terms in A had irrelevant quotations. B failed inline ID checks on seven. |
| Image | 1/1 | 0/1 | Green circle observed correctly. B failed citation binding. |
| Video | 1/2 | 0/2 | Both indexed red at 0 ms and blue at 500 ms. Both returned malformed output on the later-frame question. |
| Unknown | 2/4 | 2/4 | A answered twice that the information was unspecified while attaching unrelated sources. B returned one citation mismatch and one invalid quote. |
| Overall | 9/14 | 2/14 | p95 answer latency was 23.750 s for A and 9.797 s for B. |

The recorded code `false_answer` means a non-abstaining API result for an unanswerable case. The two responses were verbal refusals with misleading citations. Neither invented a subscription price. Exact quote matching alone also let a request-limit quotation through for authentication and write-retry questions. Numeric matching cannot establish entailment, units or attribution.

B won zero pairs and lost seven. The difference was −50 percentage points with a paired case bootstrap interval of −78.6 to −28.6 points (2,000 resamples, seed 42). Two-sided exact McNemar p = 0.015625. The cases share sources and include trivial negatives. Interpret these statistics as exploratory diagnostics on a small fixture set. A representative study needs independent source clusters and an untouched test set.

### Changes motivated by failures

* **Citation repair.** SDK variant C uses the B prompt. It can add a missing inline marker only for an answer matching a contiguous extract from a verified quote with one distinct ID and no existing brackets. Other mismatches remain refusals. After inspecting A/B, we regenerated each response once and compared B and C on the identical reply. B passed 2/14 and C passed 6/14. The limit, retention, still color and first frame recovered. This is a post-hoc development result. C is excluded from online allocation. Reproduce with `python repair_trial.py tmp/trial` after a new paired run.
* **Judge disagreement.** The overall judge often praised the reference even when the application abstained. Raw approvals were 11/14 for A and 8/14 for B. Requiring both the deterministic check and the judge reduced them to 7/14 and 0/14. Missing or conflicting verdicts enter the review queue. A judge cannot override invalid evidence.
* **Orchestration.** Checkpoints use atomic replacement. After successful ingestion, resume checks assets, model names, protocols, prompts and suite hashes before reusing observations, completed answers and judged rows. Run one writer per output directory. Preserve the same code, endpoints and immutable model versions. Failures stay recorded. A crash between remote inference and checkpointing can repeat a call.

## Independent human-label calibration

[External audit](results/grounding.json) uses the manually annotated QA portion of [RAGTruth by Wu et al.](https://github.com/ParticleMedia/RAGTruth/tree/c103204b9ce28d6bbad859304bf30de72b8ed8fe) ([paper](https://arxiv.org/abs/2401.00396)). Obtain the pinned source archive separately. Keep raw data under tmp. Only identifiers, derived binary labels, predictions and metadata are recorded here.

```sh
mkdir -p tmp
curl -fL https://codeload.github.com/ParticleMedia/RAGTruth/zip/c103204b9ce28d6bbad859304bf30de72b8ed8fe -o tmp/ragtruth.zip
export JUDGE_MODEL=gemma4:e2b
python calibrate.py tmp/ragtruth.zip tmp/grounding.json
```

The grounding-only rubric asks if **every factual claim follows from the passages**. It receives the question, passages and response without labels, model names or annotator comments. Any annotated span counts as unsupported, including facts that may be true outside the passage. We filtered to good-quality QA, at most 1,800 passage characters and 500 answer characters. Selection uses seed 42, distinct source IDs, distinct full passage strings and case-folded questions. Each split has ten supported and ten unsupported examples.

The training split fitted two Laplace-smoothed support frequencies of 0.417 for negative and 0.583 for positive predictions. These are probabilities under a balanced sampling prior. The test split remained separate. For 20/20 parsed test verdicts the confusion matrix was as follows.

| Human annotation | Judge supported | Judge unsupported |
| --- | ---: | ---: |
| Supported | 10 | 0 |
| Unsupported | 8 | 2 |

Agreement was 60%, Cohen’s κ = 0.20 and the calibrated Brier score was 0.2403 against a constant 0.5 predictor’s 0.2500. With eight false accepts among ten unsupported examples, this judge cannot grant automatic approvals. The sample is small and deliberately balanced. It cannot establish deployment prevalence, image/video fidelity, or calibration of the separate full-answer rubric. Dataset overlap with model training is unknown.

### Reviewing this application

Provide only the [blinded file](results/local/blind.json) and the original assets to reviewers. Regenerate the media with `fixtures.media()`. Require a correct answer to the question, adequate supporting quotations, the right page or frame, and no unsupported claims. Check visual statements against actual pixels. For an absent reference require an explicit abstention. Have reviewers independently adjudicate disagreements. Preserve one final decision per review ID in a separate copy. Set reviewer to a pseudonym and accept to a JSON boolean. Never mark a machine judgment as human.

Run `python benchmark.py results/local --labels tmp/reviewed.json`. The audit rejects duplicate or unknown IDs, non-human origins, empty reviewers and nonboolean labels. Reviewer identity is self-declared. Keep reviewed files private. Unlabeled cases and missing predictions do not enter κ and prevent promotion. There are currently zero human labels for these specific 28 answers.

## Proposed stakeholder checks

These are proposed engineering defaults. Product, reliability and review owners have yet to sign off. The executable decision in `groundwork.assurance.summarize` can only recommend review.

| Owner | Candidate requirement |
| --- | --- |
| Product | At least 100 pairs and evidence of improvement at two-sided p < .05. At least 95% overall and 90% on each of PDF, image, video and unknown with 20 or more cases per slice. |
| Trust | Zero non-abstaining unknowns or provider errors. At least 95% joint deterministic and judge passes. Review every disagreement. |
| Evaluation | Full application-specific human and judge coverage, at least 20 human examples per class and κ ≥ .70. External QA calibration cannot satisfy this check. |
| Reliability | Answer p95 ≤ 10 seconds. Separately review ingestion time, long clips, queue saturation, real traffic, persistence and incident response before rollout. |

CI runs without credentials or model calls. It checks test behavior, reconstructed summary statistics, source separation and report integrity. A passing CI check permits code review only. GitHub main protection requires current branches, the GitHub Actions quality job, resolved review threads and a fresh independent approval, including for admins. Force pushes and deletion are disabled. No deployment or auto-merge is configured.

## Online pilot and rollback

Keep B at zero until release review. In an approved pilot pre-register the exposure window, allocation, target effect and stopping rule. Use a new experiment ID per revision. For example, with GROUNDWORK_EXPERIMENT=pilot-01 and GROUNDWORK_B_PERCENT=10, 10% of new random session IDs are assigned to B in expectation. A session keeps its arm. Repeat users can have multiple sessions.

```sh
python -m groundwork.monitor groundwork.sqlite3 pilot-01
```

Use the fraction of **exposed sessions with any helpful rating** as the pilot metric. The independent-session Newcombe interval compares B minus A using Wilson limits. This metric combines propensity to respond with satisfaction. Interpret alongside coverage, wrong-source reports, model failures and p95. Only sessions with a recorded chat attempt enter the analysis. No real-user pilot has run.

On worsening error rates, unsafe answers or p95 breaches, return B to zero and restart the worker with a fresh experiment ID. This clears active sessions. SQLite retains pseudonymous cohort and turn IDs, timing, outcomes and ratings. Set a retention window and schedule `Monitor(path).purge(before_epoch_seconds)` according to the approved policy. Provider 429/502/503/504 responses have at most two retries. A failed attempt may still incur charges. Successful chat replay is scoped to a live session and request ID. Uploads and external billing are outside that guarantee.
