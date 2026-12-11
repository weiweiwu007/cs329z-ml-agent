# Decision record: A–D study (`abcd-v1`)

**Status: approved by the user on 2026-11-04.** The Spambase demo has run
(`docs/2026-11-04_mlp-demo_RESULTS.md`), and Covertype now replaces it as the MLP task (see the last section).
The whole study runs unattended from one command, using `configs/study/v1.json`. That approval was
the only one: there are no later human steps. The full four-task study has not been run.
Provenance: **User** = decided by the user in
chat; **Codex** = Codex's recommendation; **Claude** = default added on 2026-11-04.

## Goal

Which agent design turns a limited experiment budget into better models? Two switches, from
the TA's request to study design decisions rather than build another MLE system:

| Arm | Detailed error report | Separate reviewer | Decides with |
|---|---|---|---|
| A | No | No | LLM |
| B | Automatic | No | LLM |
| C | No | Yes | LLM |
| D | Automatic | Yes | LLM |
| Random (reference) | No | No | Random draws from its own ranges |

Report effect: B−A, D−C. Reviewer effect: C−A, D−B. Interaction: (D−B)−(C−A). **User**, 2026-11-04.

## Tasks and constraints

**User decision, 2026-11-04: we set only constraints. Agents get no menu.** As in real MLE work, the
rule setter fixes the resource budget and the agent decides everything inside it.

| Constraint | Spambase (MLP) | CIFAR-100 (CNN) | SST-2 and MRPC (BERT-Tiny) |
|---|---|---|---|
| **Maximum parameters** | 0.5M | 20M | 6M |
| **Experiments per run** | Up to 20, including the baseline. A guard, not the real limit | same | same |
| **Time per experiment** | 4 × the slowest measured baseline | same | same |
| **Total compute** | 9 × the mean measured baseline. **This is the real budget** | same | same |
| **Metric, data, grader** | Fixed | Fixed | Fixed |
| **Starting point only** | MLP 128→64, AdamW, lr 1e-3, batch 128, 50 epochs | ResNet-18, SGD, lr 0.1, batch 128, 100 epochs | BERT-Tiny, linear head, AdamW, lr 1e-4, batch 32, 4 epochs |

**The agent decides:** depth and width (any number of layers and units under the ceiling), training
length, optimizer, learning rate, batch size, momentum, weight decay, dropout, schedule and warmup,
label smoothing, class weighting, sampling, and input handling. Numbers can be any value the schema
allows. A pretrained encoder cannot change shape, so on text tasks the agent shapes the head, what
to freeze, and sequence length.

**Lists that remain, because they are the algorithms the code implements:** activation, optimizer,
schedule, normalization, pooling, feature preprocessing, augmentation, and class balancing.
Schema bounds are only there to keep values meaningful, such as dropout below 1 or at most 16 hidden
layers. Fields a model family does not use stay inactive.

**What compute counts.** Training, validation, and checkpoints. Process startup is recorded but not
charged, because on a small task it would otherwise be most of the budget and hide the choice between
long and short runs. A run ends when under 10% of a baseline's compute remains.

**Compute is the real budget (user decision, 2026-11-04).** An agent can spend it on a few long runs
or on many short ones to screen ideas, which is the tradeoff a human engineer faces. Attempts past the
first few are shown in a compact table of every attempt, so none are forgotten.

**Over a limit is not an experiment.** Checking a model against the ceiling is free in real work,
so a recipe that breaks a rule goes back to the agent, up to twice per decision, without using an
attempt. After that the attempt is lost. A trial that runs past its time limit is stopped and counts.

**Efficiency.** Agents are told to raise the score and, among models scoring about the same, prefer
fewer parameters and less compute. Results report score and size side by side (`fig6`, `runs.csv`)
rather than combining them into one score, because any weighting would be an arbitrary choice.
The selected model is still the one with the best validation score.

**Random search needs ranges to draw from.** These belong only to that reference arm, are never shown
to agents, and sit in the protocol as `random_search`. They cover conventional ranges centered on the
same starting points, with learning rates that suit each optimizer (AdamW 1e-4 to 1e-2 and SGD 1e-3
to 0.3 on Spambase). Draws are redrawn if over a limit, or if they need over 2.5 × the baseline's
training steps, because this arm cannot read timings as agents do. Status: Claude's default.

## Data

| Task | Train / validation / test | Source and pin | Status |
|---|---|---|---|
| CIFAR-100 | 45,000 / 5,000 / 10,000 | Official binary; stratified split of official train, seed 20261104 | User chose the dataset; split is Claude's |
| Spambase | 60 / 20 / 20% of 4,601 | UCI 94; stratified, same seed. Duplicate rows kept | Claude |
| MRPC | 3,668 / 408 / 1,725 | `nyu-mll/glue@bcdcba7`, as published | Claude |
| SST-2 | 67,349 / 872 / 1,821 | GLUE; **test labels from `SetFit/sst2@00ea8cc`** by exact text | Claude; **needs decision** |
| BERT-Tiny | | `google/bert_uncased_L-2_H-128_A-2@30b0a37`, safetensors SHA-256 pinned | Claude |

GLUE withholds SST-2 test labels. Preparation stops if any sentence fails to match exactly.
Alternative if unwanted: split the 872 validation rows in half (a much noisier score).
Validation splits are small on text (408 and 872 rows), so one row moves accuracy 0.1–0.25%.

## Execution

| Setting | Value | Status |
|---|---|---|
| Attempts per run | Up to 20, including baseline; compute usually ends a run first | User |
| Seeds | 1, 2, 3, same across arms | Codex count; values Claude |
| API calls per run | 80 limit, to leave room for 20 attempts, reviews, and recipe repairs | Claude |
| Optional report requests | 0; B/D still get reports automatically | Codex |
| Stop at target | **No**: keeps complete curves; time to target is still derived. An agent's request to stop is logged and ignored, since random search never stops | Claude; changes Codex's default |
| Shared baseline | Trained once per task/seed; each arm charged its measured cost | Claude |
| Random-search arm | Included; about 20% more training | Claude; in the original proposal |
| Devices | All tasks on GPU, one job per GPU | User, 2026-11-04 |
| Precision | FP32, deterministic algorithms | Codex |

## What agents are told

**User decision, 2026-11-04: agents should think like human engineers.** `configs/policy.json` tells
them to diagnose what limits the model, judge which settings matter most, try values far apart until
they know where a setting works, refine only when measurements justify it, and spend the budget
deliberately. It says how to think and gives no values, so it stays consistent with constraints only.

All arms get identical instructions. Beyond the policy file, they are told facts that affect their
choices: the constraints above; attempts continue until the cap or until compute runs out; all attempts share one seed, and initial weights when the shape is unchanged, so
an unchanged recipe reproduces its result and adds nothing; and each task's general knowledge cards
(experiment discipline, WSD, BOHB), which originally reached only Spambase through a naming gap.

## What is stored

| Object | Kept | Not kept |
|---|---|---|
| Model weights | Initial and final-epoch, with optimizer and RNG state | **Weights at earlier epochs** |
| Validation outputs | Raw logits, labels, and IDs at every epoch | |
| Text inputs | Token IDs per trial; raw text once per run | |
| Agent records | Every context, output, plan, review, report, usage | |
| Training telemetry | Per-epoch loss and metrics, steps, examples, peak GPU memory | Per-step gradients, activations |

Later analysis without rerunning: any metric, threshold, or calibration at any epoch; all behavior
analysis. Not possible without rerunning: per-class analysis of intermediate weights, or continuing
training from an earlier epoch. Because agents now choose training length and sequence length, disk
use depends on their choices. At the starting settings the full study needs about 80–95 GB; if agents
often train much longer, it could reach a few hundred GB. Provision 300 GB for the full study. The
20 GB disk guardrail stops new jobs before the disk fills. The Spambase demo needs under 5 GB.

## Cost and time

**Training runs now vary,** because the agent chooses how to spend its compute. At most 20 per run,
though normal-length experiments use the budget after about 9. GPU time stays bounded by the budget:
9 × the baseline per run, across 5 arms and 3 seeds, for each task.

**Time is unmeasured until the baselines run.** Assuming 20–40 minutes per CIFAR baseline on a current
GPU, the full study needs roughly 45–90 GPU-hours, almost all CIFAR: about 2–4 days on one GPU, or
12–24 hours on four. The Spambase demo should take about 1–2 hours, mostly waiting on the model.

**API.** Measured on 2026-11-04: 5 calls on `gpt-6-luna` cost $0.0022, about 3,300 input and 900 output
tokens each. Later prompts are larger, and costs below are estimates. Key credit: about $199.

| Model | Price per 1M in / out | Spambase demo | Full study |
|---|---|---|---|
| `openai/gpt-6-luna` (chosen) | $0.10 / $0.50 | under $1 | $1–3 |
| `openai/gpt-6-sol` | $2 / $10 | $3–10 | $15–40 |
| `anthropic/claude-opus-5.5` | $4 / $20 | $6–20 | $30–80 |

## How it runs: no human in the loop

```bash
.venv/bin/python -m rsi_ml autopilot --protocol configs/study/v1.json --data data --out studies/abcd-v1 --env-file ~/.config/rsi_ml/api.env --execute
```

Data → baselines → targets and budgets → all agent runs → figures → test scores. Rerunning the same
command continues where it stopped and never repeats finished work. Progress is in
`studies/abcd-v1/autopilot.json`.

| Decision | Automatic rule, fixed before any agent runs | Status |
|---|---|---|
| Target | Remove 10% of the baseline's remaining error: median + 0.10 × (1 − median) | Claude |
| Per-trial time limit | 4 × the slowest baseline | Claude |
| Total compute limit | 9 × the mean baseline, so slow choices have a real cost | Claude |
| Model | `openrouter/openai/gpt-6-luna`, provider-default reasoning | User, 2026-11-04 |
| API check | One real call shaped like the largest prompt, before any training; about $0.05 | Claude |
| A job fails | Recover and retry. It gives up only after 5 passes in a row finish nothing, waiting 10 to 60 minutes between them | Claude |
| Test scoring | After all runs, on the validation-selected model; agents never see it | Claude |

**Guardrails, the only reasons it stops by itself.** Running jobs finish, nothing new starts, and
`autopilot.json` says why. Figures are still written.

| Guardrail | Limit |
|---|---|
| Free disk | Under 20 GB |
| API spending | $100, far above the estimated $1–3 for the full study |
| The API check fails 3 times | Key, credit, or model is unusable, or answers are cut off. Stops before any GPU time |
| A baseline cannot finish | That task has no valid starting point |

**A study's settings are frozen at its first run.** The policy and task templates are copied in.
Rerunning with different settings is refused, so one study cannot mix versions; use a new `--out`.
Adding seeds is the exception: new seeds train and keep the targets already fixed. Guardrail limits
can also be changed.

**Machine faults are not agent decisions.** A lost GPU, a full disk, a killed worker, or a provider
outage stops that run at a resumable point and consumes no attempt. A broken GPU slot stops taking
work so healthy ones finish the queue. Out-of-memory counts as that attempt's failure, because it
depends on the model and batch size chosen, on hardware every arm shares.

**What agents can do to the machine: nothing.** They return schema-validated recipe values. They
have no shell, file, or network tools, and training is trusted code, so an agent cannot delete data
or touch the VM. The pipeline never deletes run artifacts; partial work is moved aside.

## The go-ahead covered

- The starting points above. The constraint design itself is the user's own later decision.
- SST-2 test labels from `SetFit/sst2`. Alternative: half of validation, a much noisier score.
- The random-search arm, and running past the target.
- The automatic rules and the guardrails above. The model was changed afterward by user decision.

**Scientific risks to accept or address**

- **The model choice is a stated hypothesis (user decision, 2026-11-04, before any result).** A cheaper
  model has more room to benefit from reports and a reviewer, so A–D may separate more clearly. It is
  not guaranteed: a model too weak to use the extra evidence would flatten the differences instead.
  Findings apply to this model tier. To stay honest, do not switch models after seeing results and
  report only the clearest one; if a second model is run, report both.
- **It may still read as LLM-guided hyperparameter search.** Agents now choose numbers and model
  shape freely, but they still cannot write code. Random search is the honest check: if it ties A–D,
  that is the finding.
- **Attempt counts will differ between runs.** Compute ends most runs, so an arm that screens with
  short runs tries more ideas. That is intended: read results against compute, not experiment number.
- **Three seeds is thin.** The TA named variance directly, and a whole agent run is one sample. Seeds
  can be added later without rerunning anything, and the cheap tasks can take far more.
- **Agents versus random search is not a pure comparison.** Agents are told to use little compute,
  and random search ignores that. The A–D contrasts all share the wording and are unaffected.
- **This study does not test self-improvement,** the proposal's original central question. That is
  a later stage using the frozen best workflow. The existing `improve` command is a reflective
  revision loop, not GEPA.

## Covertype MLP run (`mlp-covertype`), 2026-11-04

**Why:** on Spambase the starting model left about 0.2 test points to gain, and one validation row was
worth 0.11%, so the designs could not separate. **User** decided to replace it with a harder MLP task and to
cap the run at about 2 hours. `configs/study/v1.json` still lists Spambase; update it if the full study runs.

| Decision | Setting | Source |
|---|---|---|
| Dataset | UCI Covertype, dataset 31, `covertype.zip` sha256 `89a975c2…105f6d`; 581,012 rows, 54 features, 7 classes | **User** chose the task; **Claude** chose the UCI copy |
| Split | Stratified 60/20/20, split seed 20261104, duplicates kept; labels renumbered 1–7 to 0–6 | Same rule as Spambase |
| Preprocessing | Standardized from the training split unless an agent chooses otherwise | Same as Spambase |
| Starting model | 54→128→64→7 (15,751 parameters), same recipe as the demo except epochs | Same as Spambase |
| Starting epochs | **5, down from 50** | **User** lowered compute, the limit that actually binds |
| Compute budget | Same rules: 9× the starting run per run, 4× per attempt, set from measured times | Same as demo |
| Random search | Same ranges, with epochs 3–10 instead of 25–100, the same 0.5×–2× ratio | Follows starting epochs |
| Other limits | 500k parameters, 20 attempts, 1000-epoch limit, 3 seeds, A–D plus random, `gpt-6-luna`, accuracy | Same as demo |
| Starting run ceiling | 1800 s, a safety limit for the starting run only | **Claude** |
| Stored | Each attempt's validation logits per epoch (float32), labels, row IDs, final checkpoint, curves, all agent inputs and outputs | Same as demo |
| Not stored | Per-epoch model weights and training-set outputs | Same as demo |
| Location | `/home/ml-agent`, because the VM's root disk is wiped on pause | **User** |

The published tuned MLP reaches 96.2% on this data ([Gorishniy et al. 2021](https://arxiv.org/abs/2106.11959)),
using a different split and far more training, so it is context and not a target. The run's target comes
from the usual rule. A 5-epoch start is deliberately cheap, so the first gains will come from simply
training longer; gains after that are what could separate the designs. Measured on two L4s, one per run:
34 minutes, 7.1 GB, and $0.19. Results are in `docs/2026-11-04_covertype_RESULTS.md`.

## Covertype with more compute (`mlp-covertype-600s`), 2026-11-04

**Why:** the 168-second budget fit only about two long attempts, so one early decision settled most runs. After
seeing that result, **User** judged it too tight and asked for 600 seconds per run. This is a separate study; the
168-second run stays as it is, and both should be reported. Compute was widened after seeing results, so this run
is a follow-up to the first, not a replication of it.

| Decision | Setting | Source |
|---|---|---|
| Compute per run | **600 s, up from 168 s**, set directly instead of derived | **User** |
| Compute per attempt | 267 s, up from 79 s, keeping the existing 4:9 ratio to the run budget | Same rule |
| Starting recipe | Unchanged, including 5 epochs, so the budget is the only change for A–D | Same as the 168-second run |
| Random search | Epochs 9–36 and a step cap of 9× the starting recipe, up from 3–10 and 2.5× | Same rule: 600 s is 9× what about 18 epochs take, so 0.5×–2× of 18 epochs and a cap of 2.5× those 18 |
| Target | Derived by the usual rule from the retrained starting models | Same rule |
| Everything else | Dataset, split, 500k parameters, 20 attempts, 3 seeds, model, storage, two L4s with one per run | Same as the 168-second run |

Measured: 95 minutes, 17 GB, and $0.39, with no run reaching the 20-attempt limit. Results are in
`docs/2026-11-04_covertype-600s_RESULTS.md`.

## CNN and text baseline screening before A–D, 2026-11-18

**Source: user decision in chat.** First evaluate the proposed starting models. If a task is
already nearly solved, consider replacing it with a harder task, as with Spambase and Covertype.
The upcoming phase is baseline screening only; it must not automatically start the full A–D study.
This overrides the earlier automatic transition for the not-yet-run CNN and text tasks.

- Start with the existing proposed recipes for CIFAR-100, SST-2, and MRPC, using the existing
  seeds 1, 2, and 3. The user's current instruction remains **do not launch yet**.
- Review validation accuracy/F1, learning curves, seed variation, validation-set resolution,
  compute time, and model size together. Keep a reasonable, properly trained starting model.
- Choose whether to retain or replace each task with the user before the full comparison.
  No numerical "too high" cutoff has been agreed; high accuracy alone is not an automatic rejection.
  Final test scores must not guide task selection.
- Lock retained tasks, starting recipes, and task-specific compute limits before A–D.
  Record any replacement as a new task protocol, preserving the screening artifacts and the reason.
- Reuse compatible baseline artifacts with their provenance when the task and recipe are retained.
  After the main study is authorized and launched, the optimization loop remains unattended.

No settings were changed in executable configs and no experiments were launched by this update.

### Authorized baseline execution, 2026-11-18

The user supplied `root@217.18.55.183`, selected two L4s, and authorized exactly nine baseline
trainings, followed by validation scores, learning curves, runtime, and pausing that VM.
This supersedes "do not launch yet" for these baselines only. A–D and random-search runs,
agent API calls, test scoring, and automatic retries of partially trained baselines remain excluded.

Compact decision record (all scientific settings inherited from `configs/study/v1.json` and
the preceding user-approved baseline table; no numerical recipe changes):

- **Goal / invariant method:** assess whether each properly trained starting model leaves useful
  validation headroom. No experimental intervention or architecture search; seeds 1/2/3 are repeats.
- **Data:** CIFAR-100 official binary, 45,000/5,000 training/validation, stratified seed 20261104;
  pinned GLUE `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`, SST-2 67,349/872 and MRPC 3,668/408.
  Existing preparation materializes test files, including the pinned SetFit exact-text mapping;
  test scores are neither computed nor used. The final SST-2 test-label decision stays deferred.
  Source URLs, byte hashes, row selections and class mappings are saved in data manifests.
- **Preprocessing / models:** CIFAR remains 32x32, train-only mean/std, training crop/flip,
  CIFAR ResNet-18, 100 epochs, SGD LR .1/momentum .9/weight decay .0005, batch 128, cosine.
  Text uses `google/bert_uncased_L-2_H-128_A-2@30b0a37ccaaa32f332884b96992754e246e48c5f`,
  fixed-length 128-token padding/longest-first truncation, fresh linear head, full fine-tuning,
  four epochs, AdamW LR .0001/weight decay .01, batch 32, dropout .1, cosine/10% warmup.
- **Randomness / precision:** seeds 1/2/3 cover initialization, shuffling, dropout and augmentation;
  FP32, deterministic Torch algorithms, one CPU thread per worker. No AMP or TF32 change.
  Python 3.13.13 is restored under persistent `/home`; existing pinned packages are reused.
  Hardware, package versions, source SHA-256 values and training fingerprints are recorded.
- **Outputs / storage:** raw, unnormalized float32 validation logits every epoch:
  CNN `[5000,100]` x100, SST-2 `[872,2]` x4, MRPC `[408,2]` x4, per seed; int64 labels and
  source row IDs accompany them. Text int64 token IDs/masks/types `[N,128]` are also retained.
  Preserve initial weights, final model/optimizer/RNG state, full epoch curves, config and logs.
  Estimated new data/artifact storage 3–6 GB, plus the restored Python runtime; 67 GB was free.
- **Information not stored:** intermediate-epoch model weights, gradients, activations and full
  training-set predictions. Saved logits support later validation metrics, confidence/calibration
  and error analysis without retraining; earlier-weight inference/resumption is not available.
  No softmax, centering, averaging, quantization or fitted representation replaces stored logits.
- **Analysis:** report final-epoch validation accuracy (CNN/SST-2) or positive-class F1 (MRPC),
  per-seed curves and task-wise mean/sample standard deviation. No test selection, curve smoothing,
  fitting, pooled cross-task score or best-epoch checkpoint selection.
- **Execution / cost:** one job per L4, only `study-run --stage baselines`; no `autopilot`.
  Existing timeout ceilings per seed: CNN 14,400s, SST-2 3,600s, MRPC 1,800s.
  Aggregate maximum charged compute 16.5 GPU-hours, not an expected ETA; actual throughput will
  be measured from the first epochs. LLM API cost is zero; provider rental cost is tracked separately.
  Preserve at least 20 GB free disk before starting further jobs.
- **Timing / resume:** report charged compute and startup/preparation wall time separately.
  Completed baselines are skipped. Interrupted baselines are preserved but would restart from
  the beginning; do not restart a partially trained baseline without the user's decision.
- **Boundary / persistence:** isolated code and study under `/home/ml-agent-baselines-20261118`;
  original MLP code/data/results stay untouched. Copy back results and provenance, verify hashes,
  then pause the matching JarvisLabs instance as explicitly requested. No full-study authorization.

No unresolved choice changes baseline train/validation computation. Actual runtime and rental cost
are measurements, not assumed results; final-test and A–D scope decisions remain outside this phase.

Preparation addendum: the pinned SetFit exact-text join failed for 90 official SST-2 test rows.
For this validation-only phase, explicit `baseline_only=True` preserves all 1,821 official test
sentences with their original withheld labels (-1). No labels are invented and no rows are removed.
Training and validation retain their original GLUE data and hashes. The manifest marks test labels
as withheld and test evaluation as disallowed; default labeled preparation still rejects unmatched
rows, and cached preparation cannot silently switch modes. Six data-only checks passed remotely.
This does not resolve or change the deferred final-test protocol.

Execution batching: because the official CIFAR archive transfer repeatedly fails, run the six
ready text baselines first under `text-baselines-20261118`, then the three CNN baselines under
`cnn-baselines-20261118`. Both configs are task subsets of the authorized nine-baseline protocol;
recipes, data, seeds, GPU assignment rule, storage and timing limits are unchanged. Run these
batches sequentially, with at most one training job on each GPU. No baseline is duplicated.

### Baseline screening completed, 2026-11-19

All nine authorized baselines completed without retries: CIFAR-100 at 100 epochs, SST-2 and MRPC
at four epochs, seeds 1/2/3 for each. Final validation means (sample standard deviations):
CIFAR-100 accuracy 77.29% (0.42 percentage points), SST-2 accuracy 82.03% (0.33 points), and
MRPC positive-class F1 82.26% (0.88 points), with MRPC accuracy 71.98% (1.44 points).
Mean full job times were 32.04 minutes, 73.80 seconds and 11.35 seconds, respectively.

The complete local archive is `artifacts/baseline-screen-20261118/remote/`: 699 files,
3,946,863,679 bytes, verified against the remote SHA-256 inventory. Verification also checked all
epoch counts, retained raw-output schemas, checkpoint hashes, and final accuracy/F1 recomputed
from saved logits. The overview, per-seed CSV and report are in the adjacent `reports/` directory;
verification and the observed provider pause receipt are in the adjacent `provenance/` directory.

JarvisLabs showed **Agentic MLE / 2 x L4 / Paused** after the authorized pause. Its live hostname
before pause was `jl-563811`; the experiment directory and restored Python runtime are persistent
under `/home`. No A–D experiments, random search, agent API calls or final-test scoring were run.
Task retention, agent-stage budgets/targets, and the final SST-2 test-label protocol remain for
the user's next decision. Do not automatically transition these baselines into an agent study.

### Autonomous agent study authorized, 2026-11-19

The user now explicitly delegates execution and methodological revisions: "you are on full
autonomy from now on. get the project done with sound results ... clearly presentable results.
make modifications on your discretion. I will be gone." This supersedes the preceding
baseline-only boundary and the need to ask about each proposed change. It does not justify
selecting only favorable outcomes. Preserve each protocol version and report all completed rounds.

The delegated decision is to retain CIFAR-100, SST-2 and MRPC, use A/B/C/D plus random search,
and complete seeds 1/2/3. Freeze `configs/study/cnn-text-abcd-20261119.json` before paid work.
Run the 15 seed-1 searches first; after checking execution and scientific validity, run the
remaining 30 under the same settings. Existing baseline receipts are reused, not retrained.
No MLP retraining, test scoring, external submission or public publication is included.

The compact scientific record is `docs/2026-11-19_agent-pilot_PREFLIGHT.md`, with the following
authorization addendum: full scope is now 45 searches (15 first-round plus 30 confirmation),
MRPC 600 seconds total / 240 seconds per candidate is accepted under delegated discretion,
and all three seeds use targets derived from the already measured three baseline seeds.
CNN remains 17,250/7,714 seconds, SST-2 610/283 seconds. All totals include the adopted
baseline charge. Three-seed maximum new charged compute is approximately 68.7 GPU-hours.
Two-L4 elapsed time is estimated at 35–45 hours plus unusual provider delays, not a guarantee.
The operational envelope is 100 additional GPU-hours including any justified follow-up,
and the existing $100 API spending guard (checked between jobs, not a hard billing ceiling).

All data/preprocessing/model pins, FP32 determinism, code-based graders, A–D information
access rules and raw-output retention remain as recorded in the preflight. The supplied VM
is `root@217.18.55.144`, hostname `jl-563811`, with the same two L4 UUIDs. Python3.13.13,
Torch2.14.1+cu130 and Transformers4.57.6 are verified. Source hashes match the baseline snapshot.
The new execution root is `/home/ml-agent-study-20261119`; data and source baselines remain
under `/home/ml-agent-baselines-20261118`. Original MLP work is untouched.

Preserve all raw per-epoch validation logits, labels/row IDs, initial/final checkpoint states,
text tokens, agent records, timing and telemetry. Free disk is about63GiB; retain the20GiB
guard. Copy completed artifacts to available local storage without deleting remote data;
if capacity constrains completion, stop new jobs safely rather than reduce retention. Record
each completed-run hash inventory. A saved failure may be diagnosed and safely resumed under
the new delegation; preserve original attempts and never silently count a restart as a fresh
successful observation. Training continues unattended within the frozen comparison.

Success means valid, interpretable evidence: performance above the starting models, A–D
contrasts with three seeds, behavioral failure/success cases and actual costs. Ties or
negative findings stay visible. Any training-method change requires a new protocol and a
compatible baseline; changing a plot or analysis never substitutes for rerunning a changed
method. Final test labels and the original RSI/self-improvement claim remain outside this
design-ablation study. After results and reusable artifacts are verified, pause the supplied
VM to avoid idle cost under this completion delegation.


### V2 redesign and current execution boundary, 2026-11-19

The user subsequently requested substantially different A–D designs informed by current
MLE-agent research and allowed reconsidering the MLP experiment. The latest supplied research
instructions state: "Do not launch until all unresolved material decisions have been answered."
This supersedes the earlier broad interpretation of autonomous discretion for new material
choices. No automatic promotion of a proposed V2 configuration to approved is permitted.

V1 SST-2 seed-1 A/B finished their active searches unchanged; no queued C/D/random or CNN/MRPC
searches launched. Drain/exit receipts remain under the original V1 study's provenance directory.
Three starting MLP baselines completed on the current L4 hardware and remain separate from agent
results. Existing data, baseline outputs and V1 experiments are preserved.

Implement V2 in separate modules and use the source-grounded design in `V2_DESIGN_20261119.md`:
global-best versus two actual recipe lineages, crossed with direct proposals versus focused
component changes and comparative lessons. All designs receive automatic detailed diagnostics.
The first completed recipe in a branch remains its local parent even below the shared baseline;
global-best scoring always retains the baseline. This ensures branch exploration is real.

`V2_PREFLIGHT_20261119.md` records the proposed five-search Covertype pilot and all material
choices, retention, measurements and limitations. `research-v2-mlp-pilot-20261119.json` is proposed,
not executable. The full 60-search config is also proposed; its model switch and larger CNN
budget are not approved simply by having been written into a file. No V2 research experiment or
live Sol inference has launched. Fixture tests use synthetic receipts and are not research results.


### V2 model selected: Luna, 2026-11-19

The user explicitly instructed “Use luna.” Update both proposed V2 configurations to
`openrouter/openai/gpt-6-luna`, uniformly across A–D, and update the price card to $0.10/M
input and $0.50/M output (https://openrouter.ai/openai/gpt-6-luna, verified in this conversation).
Use exact fractional-rate reservation arithmetic rounded upward to integer microdollars.
Preserve the prior Sol proposal snapshot and receipts; do not reopen a ledger under changed
pricing. This resolves the model choice. The proposed five-search pilot and larger study
remain pending their recorded scope approval; budgets, seeds, datasets and methods do not
change with the model update. No live API calls or model-training experiments are part of
this implementation change.


### V2 five-search pilot authorized, 2026-11-19

Following the explicit Luna selection, the user said “keep going i guess? make it work.”
This resolves the reviewed five-search Covertype seed-1 pilot scope, new A–D design and shared
$25 API ceiling. `V2_PILOT_APPROVED_20261119.md` is the complete frozen record. The approved
config keeps training recipes, dataset, seeds, limits and retention unchanged. Three synthetic
API role checks are included in the same cap; they are not research experiments. Execute only
this pilot, preserve all outcomes, and analyze before considering separately approved scale-up.
The full 60-search config stays proposed. No test scoring or submission is authorized.

### V2 pilot completed and independently checked, 2026-11-19

All five approved searches completed under the frozen source and protocol. The initial live
selector check exposed DSPy's ambiguous Python-object output instruction. Before training,
the V2-only JSON contract was repaired and 74 VM checks passed; the failed paid response was
retained and the three role checks were repeated once. See
`V2_API_INTEGRATION_FIX_20261119.md`. Four compatibility calls and 105 research-role calls
totaled $0.511329795 in provider charges; every ledger entry is settled. No API cost is omitted
for rejected outputs, and this amount excludes GPU rental.

Best validation accuracies: baseline 81.825614%, A 89.697251%, B 89.865923%, C 88.649077%,
D 91.661073%, random 83.147450%. Charged seconds including the adopted baseline and diagnostics:
A 598.7083, B 599.5762, C 598.6005, D 371.8951, random 600.16 (rounded; final timeout, no score).
D stopped at 20 attempts, not 600 seconds. The true elapsed run times remain separately
reported; D used more API calls and was not faster in elapsed time than B.

The independent NumPy-only audit verified all five selected models' saved FP32 logits,
accuracy, macro-F1, artifact hashes and validation-label/source provenance. All original
outputs remain on persistent `/home/ml-agent-v2-20261119`. A full local archive is being copied
because the Mac now has sufficient free space; checksum verification must finish before
claiming that copy complete. The authoritative inventory is
`provenance/archive_inventory.json` within the study (2,847 files, 6,030,336,469 bytes, excluding
the inventory itself; inventory SHA256
`735285bfc594e5f299e5b263b8a2675f11cbf9602193dd89f7952d9e28cfe148`).

Interpretation is limited to one Covertype seed. D's observed improvement came from width
exploration followed by longer training of the wider model. The records do not demonstrate
cross-branch transfer, and lesson citations do not prove causation. C contains a useful
counterexample: it followed a lesson suggesting fewer epochs and regressed. Preserve these
findings alongside the successful trajectory. No further seeds, CNN/text searches, final-test
scoring or course submission were launched.

The complete local archive subsequently passed every file-size/SHA256 check against that
frozen inventory. Five obsolete `inflight.json` files from live monitoring were moved to
`artifacts/research-v2-20261119/live-snapshot-remnants/` and retained with their hashes;
the completed archive has no missing or extra files. Verification receipt:
`artifacts/research-v2-20261119/provenance/local_archive_verification.json`.
After a final empty GPU-process check, the JarvisLabs dashboard visibly reported
**Agentic MLE / 2 x L4 / Paused**. The full raw output remains on persistent `/home` and locally.
