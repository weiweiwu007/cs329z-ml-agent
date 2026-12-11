# CNN and transformer agent pilot: proposed execution record

Status: **approved under the user's subsequent full-autonomy delegation**. The original
15-run recommendation below remains the first phase. The active frozen configuration is
`configs/study/cnn-text-abcd-20261119.json`, which also includes the 30 seed-2/3 confirmation
runs. See the authorization addendum in `DECISION_RECORD.md` for the full 45-run boundary,
100 additional GPU-hour envelope, and permission to diagnose and document revisions.
The earlier `.proposed.json` remains as proposal history only. Do not run the old full-study
autopilot: it includes Spambase, automatic test scoring, and a baseline stage.

## Goal and scope

Measure improvement above each starting model and compare the A–D harness designs.
Proposed first round: three tasks × A/B/C/D/random × seed 1 = **15 search runs**.
This is an exploratory one-seed round, not evidence of a reliable ranking across seeds.
If settings are retained, seeds 2 and 3 can be added later under a separately authorized scope.
Earlier results remain intact if the protocol changes.

Independent variables: automatic detailed diagnostics (B/D only) and a separate reviewer
(C/D only). A/C cannot request detailed diagnostics. All arms use the same task constraints,
initial model, data, numerical training code, and compute accounting. Random search retains
its previously specified ranges as a reference; it is not a pure harness ablation.

## Proposed limits

| Task | Total charged compute per run | Candidate time ceiling | Validation target |
|---|---:|---:|---:|
| CIFAR-100 | 17,250 s (4 h 47 min 30 s) | 7,714 s | Accuracy 79.57% |
| SST-2 | 610 s | 283 s | Accuracy 84.00% |
| MRPC | 600 s | 240 s | Positive-class F1 84.44% |

Sources: CNN/SST-2 use the previously approved 9× mean-baseline / 4× slowest-baseline
rules, evaluated on all three completed seeds. Targets use the prior rule: median baseline
score + 10% of the remaining gap to 1.0. These are reference targets, not expected results.
Runs do not stop at the target. **MRPC's 600/240 s limits are a new recommendation**, replacing
the rule-derived 54/24 s to allow longer investigations. They require the user's decision.

Each total includes the reused seed-1 baseline charge: CNN 1,899.857516192 s,
SST-2 70.609524098 s, MRPC 5.975852051 s. Those baselines are not retrained.
Training, validation and checkpoint time count; startup, API waiting and preparation are
reported separately. Up to 20 attempts including the adopted baseline, 80 API calls per
agent run, maximum context 200,000 characters and maximum output 16,000 tokens are inherited.
The attempt ceiling can bind before compute runs out, especially for MRPC.

## Invariants: data, starting models and randomness

- CIFAR-100 official binary archive, SHA-256
  `58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec`;
  45,000 training / 5,000 validation examples, stratified split seed 20261104.
  Images remain 32×32, with training-split mean/std and starting crop/flip augmentation.
  CIFAR ResNet-18 starts from random initialization, 11,220,132 parameters, 100 epochs,
  SGD LR .1, momentum .9, weight decay .0005, batch 128, cosine schedule. Cap: 20M parameters.
- SST-2 and MRPC: GLUE revision `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`.
  SST-2 train/validation 67,349/872; MRPC 3,668/408. Reuse existing selected rows and hashes.
  BERT-Tiny `google/bert_uncased_L-2_H-128_A-2` revision
  `30b0a37ccaaa32f332884b96992754e246e48c5f`; starting linear head, full fine-tuning,
  4,369,666 parameters. Four epochs, AdamW LR .0001, weight decay .01, batch 32,
  dropout .1, cosine/10% warmup, CLS pooling, 128-token padding/longest-first truncation.
  Cap: 6M parameters; pretrained encoder shape remains fixed.
- Same constraints-only recipe policy and implemented algorithm choices as the original study.
  Agents may alter training recipes, CNN shape, and text head/freezing/sequence length within
  those constraints; model selection uses final-epoch validation scores, not best-epoch scores.
- Seed 1 controls initialization, shuffling, augmentation and dropout. Reuse initial weights
  when shape matches. FP32 and deterministic Torch, one CPU thread per worker, unchanged.
  API output is stochastic; an ML seed does not make model-provider responses deterministic.
- Test scoring is disabled. SST-2's original withheld test labels remain -1 and cannot be scored.
  No test outcomes guide task selection or agent decisions.

## Storage and later analysis

Preserve raw, unnormalized **float32 validation logits for every epoch**: CNN `[5000,100]`,
SST-2 `[872,2]`, MRPC `[408,2]`; matching int64 labels, source row IDs, epoch identifiers.
These are classifier logits, not probabilities, sampled labels or averaged outputs. Retain
initial weights and final model/optimizer/RNG checkpoint, per-epoch curves, all recipes,
agent contexts/plans/reviews/reports/API usage, timings, errors, source and artifact hashes.
Text trials retain token IDs/masks/types (`int64 [N,max_length]`) and raw source text provenance.

Do not discard logits in favor of argmax predictions or final scores: logits permit later
metrics, calibration, class/error analysis, and threshold choices without training again.
An uncompressed CNN logit tensor is 2 MB per epoch; 100 epochs are 200 MB before row metadata
and compression. Label-only predictions would be about 0.04 MB per epoch but lose confidence
and calibration information. Text epoch logits are 6,976 bytes (SST-2) / 3,264 bytes (MRPC).
Final checkpoints scale with parameters and optimizer state: approximately 90–135 MB for
the starting CNN model plus optimizer, and another approximately 45 MB for initial weights.

Per the locked retention policy, do not store intermediate epoch weights, gradients,
activations or training-set predictions. Alternative validation metrics remain possible;
resuming from an earlier epoch or evaluating that epoch's weights on new inputs is not.
No centering, fitting, binning, quantization or smoothing is applied to the raw saved outputs.

Existing /home storage is 100 GiB, with about 63 GiB free at this check. Approximately
15–25 GB of new pilot artifacts is a planning estimate for ordinary candidates, not a bound;
agents can change epoch counts and token lengths. Preserve the existing 20 GiB free-space
guard, which holds new jobs while active jobs finish. If storage becomes limiting, retain
all outputs and request additional storage; do not silently reduce retention or delete runs.

## Execution and estimated cost

- Verified SSH: `root@217.18.55.144`, hostname `jl-563811`; same two NVIDIA L4 UUIDs as the
  baselines, no active GPU jobs. One search job per GPU, no concurrent training on a GPU.
- Persistent Python 3.13.13, Torch 2.14.1+cu130, Transformers 4.57.6 verified after resume.
  Local and remote `training.py`, `agents.py`, and `study.py` SHA-256 values match.
  Use a new study directory under `/home`; preserve original MLP studies and baseline studies.
- Existing model: `openrouter/openai/gpt-6-luna`, provider-default reasoning. Credential file
  `/home/.config/rsi_ml/api.env` exists and is nonempty; its secret was not printed.
  The public model catalog lists this model at $0.10/M input and $0.50/M output tokens for
  ordinary contexts. No paid inference call has been made in this readiness check.
- Reuse the approved API compatibility-check procedure before search. Preserve the existing
  $100 API spending guard and 80-call/run bound. The current dollar guard is checked between
  jobs, not a guaranteed hard billing ceiling; already-running jobs may finish after it trips.
  A direct unguarded `study-run` is not sufficient. Record actual API charges and rental costs.
- Maximum additional charged training budget: about 22.9 GPU-hours for these 15 runs.
  Estimated wall time: about 12–15 hours on two L4s plus API waits/queue imbalance; actual
  training can finish earlier at an attempt limit. Rental estimate requires the live hourly
  rate; multiply actual elapsed VM hours by the instance rate, including API waiting.
- Completed jobs are never repeated. Preserve interrupted/failed artifacts and report them;
  this pilot does not authorize automatic restarts of failed jobs. No silent recipe changes.
  Ordinary agent-proposed candidate failures continue under the existing attempt accounting.
- Boundary: exactly 15 search runs; no MLP, new baselines, seeds 2/3, test scoring, or second
  protocol version. Produce reports and preserve outputs before any subsequent experiment.
  A new VM pause is not inferred from the earlier baseline-only pause authorization.

## Results to deliver

Three task panels: x = additional charged GPU compute after the shared starting model;
y = best final-epoch validation accuracy (CNN/SST-2) or positive-class F1 (MRPC) found so far.
Show A/B/C/D and random search, with the starting-model score dashed. Subtract the adopted
baseline charge explicitly. This one-seed pilot has no across-seed uncertainty band.
Also report actual attempt scores, failed/invalid attempts, API cost and total elapsed time,
and MRPC accuracy/macro-F1/class recalls to expose majority-class behavior. Do not pool task
scores into an aggregate or claim that monotonic best-so-far lines mean every attempt improved.

## Decision resolution

The user delegated these decisions after reviewing the recommendation. Retain all three
tasks; execute the first 15 seed-1 runs, then 30 seed-2/3 confirmations under the frozen
protocol if valid. Use MRPC's recommended 600/240-second limits. Diagnose failures and
version any justified revision without waiting for further approval, preserving all results.
All other scientific settings above are inherited or preserve the test-scoring exclusion.
