# Proposed V2 decision record — no research launch yet

The user requested a substantial A–D redesign and allows repeating MLP. Implementation and
fixture validation are underway. The latest user-supplied research instructions require new
material choices to be resolved before expensive execution. This record proposes those choices;
it does not convert the earlier autonomy delegation into approval for a new model or larger study.

## First execution boundary

**Recommendation: MLP only, one seed, five searches: A, B, C, D and random.**
Use `configs/study/research-v2-mlp-pilot-20261119.json`. Stop after these five searches and inspect
whether the intended behaviors occurred. No automatic expansion to other seeds or tasks.
The separate 60-search configuration remains a proposal. A one-seed pilot cannot establish
a reliable ranking; it tests execution, meaningful design separation, and promising directions.

| Decision | Proposed setting | Basis |
|---|---|---|
| Goal | Test whether preserving competing approaches and learning from focused experiments improves model development under a fixed budget | User redesign request; AIRA search/operator study |
| Invariant baseline | Same Covertype task, starting MLP, grader, dataset, seed, training adapter, diagnostics and resource limits for A–D | Existing project protocol |
| Independent variables | Global-best vs two retained recipe lineages; direct proposals vs focused component changes with comparative lessons | Adaptation of AIRA, MLE-STAR and MARS; exact bounded adaptation requires user decision |
| A–D methods | A direct/global-best; B direct/two-lineage; C focused+lessons/global-best; D focused+lessons/two-lineage | `V2_DESIGN_20261119.md` |
| Random reference | Existing seeded sampler, explicitly labeled random; same task budget, no LLM | Existing implementation, not an isolated test of either V2 factor |
| Dataset | UCI Covertype dataset 31, all 581,012 rows; archive SHA256 `89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d` | Existing pinned manifest |
| Selection | Stratified 60/20/20 split, seed 20261104; train 348,607 / validation 116,202 / test 116,203; labels 1–7 mapped to 0–6 | Existing project protocol |
| Preprocessing | Start with train-fitted feature standardization; raw features retained. Agents may choose supported preprocessing within declared recipe fields. No image resizing applies to MLP | Existing trainer and constraints |
| Starting model | 54→128→64→7 MLP, ReLU, dropout 0.1; AdamW LR .001, weight decay .0001, batch 128, cosine, five epochs | Existing MLP baseline recipe |
| Model constraints | At most 500,000 parameters; 1,000-epoch safety ceiling; numeric recipe values selected by agents within constraints | Existing MLP constraints |
| Initialization | Training seed 1; each candidate starts from prescribed initialization. Parent links are recipe ancestry, not reuse of final weights | Existing trainer; V2 design |
| Baseline reuse | Adopt current-hardware seed-1 receipt: accuracy .8182561401697045, charged execution 17.295696397 s | Completed baseline under `/home/ml-agent-v2-20261119/studies/covertype-baselines-v2-20261119` |
| Compute | 600 charged execution seconds per search including adopted baseline and diagnostics; 267 s maximum per candidate; 20 attempts including baseline; stop-on-target false | Existing MLP budget; proposed pilot retains it |
| LLM | GPT-6-Luna through OpenRouter, same model for A–D; provider-default reasoning and temperature (both unset in request); up to four transient retries after the initial request | Explicit user decision on 2026-11-19: “Use luna.” Standard rates verified at $0.10/M input and $0.50/M output; V2 role integration not yet exercised live |
| API limit | 80 typed role calls per search; 200,000 prompt characters; 16,000 output tokens; shared $25 conservative reservation guard for this pilot | Proposed pilot limits; serialized requests and unknown retries remain charged/reserved |
| Randomness | Fixed dataset split; training/sampler seed 1 for pilot; deterministic FP32 Torch configuration. LLM responses are stochastic and logged, with no promise of bitwise API replay | Existing implementation |
| Timing | One search per GPU on two L4s; charged execution, preparation, diagnostics, API latency and full elapsed time reported separately | Existing timing boundary |
| Success | Valid measured model gains, actual divergent branches, evidence-linked lesson use, interpretable A–D contrasts; D is not required to win | User goal and TA design-analysis feedback |

## Outputs, retention and later analysis

- **Raw model output:** FP32 pre-softmax validation logits, shape `[116202, 7]`, for every
  completed epoch. These are deterministic inference scores, not sampled predictions or
  probability-distribution parameters. Save int64 labels and row IDs `[116202]` and int64 epoch.
  A measured baseline file occupies 5,113,892 bytes per epoch. No normalization, centering,
  quantization, binning, averaging or fitting replaces these logits.
- **Derived objects:** argmax predictions, accuracy, macro-F1, per-class metrics, confusion
  matrices and curve summaries. Agents receive compact curve summaries and detailed diagnostics;
  full epoch curves and logits remain available offline. All A–D have the same raw-evidence
  access rules. C/D additionally receive their own comparative lessons.
- **Other retained objects:** raw and transformed FP32 feature arrays `[N,54]`, preprocessing
  statistics, split source indices, starting model state dictionary, final model/optimizer/RNG state,
  recipes, all accepted/rejected typed responses and request contexts, measured comparisons,
  branch links, lesson citations, errors, usage receipts, environment and source hashes.
- **Excluded:** intermediate-epoch model/optimizer checkpoints, per-step activations/gradients,
  and test predictions. This is the previous retention policy. Epoch-level prediction analysis
  can be redone, but new inference using intermediate weights or alternative training cannot be
  recovered from logits. Initial/final checkpoints preserve those two states only.
- **Storage comparison:** scalar-only reports would be tiny but lose calibration, class/error
  and threshold analyses. Saved logits retain these options at about 5.11 MB per epoch; an
  initial-plus-final model/AdamW state is roughly 0.25 MB for the starting MLP and at most several
  MB for a 500k-parameter model, before serialization overhead. Intermediate checkpoints would
  add that cost every epoch and are not included. Pilot disk use depends on agent-chosen epochs:
  `5.11 MB × completed epochs`, plus prepared data (about 208 MB per run before lossless sharing),
  checkpoints and logs. Rough planning range 5–20 GB, not a hard bound. Current remote free space
  is about 61 GiB; stop new jobs below 20 GiB free. Do not silently reduce retention.
- **Persistence:** keep all expensive raw output on persistent `/home`; copy small reports,
  receipts and hashes locally. The Mac has insufficient free disk for a guaranteed complete
  new archive. Identical immutable artifacts may be hash-verified and hardlinked after a run
  completes; unique bytes must be preserved. Old V1 results remain separately named.

## Evaluation and execution

1. Primary MLP plot: **x = cumulative additional charged execution seconds**, subtracting the
   common adopted baseline; **y = best validation accuracy achieved so far**. Show the baseline
   and A–D separately. Each candidate is scored at its final completed epoch, not its best epoch.
   No curve smoothing or fitted trend. Completed runs that exhaust a declared resource may
   retain their available best model; crashes/inconsistent snapshots are censored.
2. Later paired-seed contrasts: B−A and D−C test branch search; C−A and D−B test the entire
   focused-refinement/lesson bundle. This is not a memory-only causal ablation. Random search is
   supplementary; its class weighting plus label smoothing can fail under the existing loss,
   so a weak random result alone is not evidence for the proposed components.
3. Behavioral plots: real experiment tree with measured scores; proportion of improved,
   regressed and failed candidates; resources spent on unsuccessful experiments; examples where
   a nonleading branch improves; evidence-linked lessons actually cited in subsequent proposals.
   A lesson citation is observed use, not proof the lesson caused a gain.
4. Shared budget and per-run limits admit work before execution. Checkpoint every expensive
   boundary. Completed receipts replay; interrupted training or API work without a trustworthy
   cost/result receipt stops for reconciliation rather than receiving an uncharged retry.
   A stop file prevents new job launches while active jobs finish unchanged.
5. Pilot resource ceiling: five 600-second budgets total 50 GPU-minutes including reused
   baselines (about 48.6 new charged GPU-minutes). Two GPUs imply roughly 25 minutes of training
   allocation; API latency, preparation and scheduling may make wall time 1–2 hours. This is
   an estimate, not measured throughput. API admission stops at the $25 ledger cap; GPU rental
   price must be read from the provider before quoting a dollar total. No test scoring.
6. Before execution, freeze approved config, decision-record hash, source hashes, dependency
   versions, data/checkpoint manifests, hardware IDs and baseline compatibility checks.

## Decisions still requiring the user

Approve the new A–D comparison and **only the five-search Covertype seed-1 pilot**, using
the user-selected GPT-6-Luna and the shared $25 API ceiling. The broader 60-search study, the proposed CNN budget
increase to 23,000 seconds per search, additional seeds and final-test evaluation are not part
of this pilot decision. Both proposed configs remain non-executable until approval is recorded.

Sources and exact adaptations: `V2_DESIGN_20261119.md` links AIRA, MLE-STAR and MARS primary
papers and implementations. These are inspirations, not claims of an end-to-end reproduction.


## Model decision update — 2026-11-19

The user explicitly selected Luna (“Use luna”). Both proposed V2 configurations now use
`openrouter/openai/gpt-6-luna` for every agent role in A–D. The source for this model choice is
the user decision; the price source is https://openrouter.ai/openai/gpt-6-luna, checked in this
conversation: $0.10 per million input tokens and $0.50 per million output tokens at standard
rates. The proposed $25 pilot ceiling, compute limits, seeds, data and A–D design are unchanged.
The dollar guard must use exact fractional-rate arithmetic rounded upward to integer
microdollars. A Sol-priced ledger cannot be reopened as a Luna-priced ledger. The old proposed
Sol build and validation receipts remain historical artifacts; a Luna build receives a new
output directory. No paid calls or training are authorized solely by this model selection.
