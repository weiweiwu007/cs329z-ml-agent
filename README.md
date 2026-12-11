# An Automatic ML Tuning Agent with Recursive Self-Improvement

CS 329Z (Engineering AI Agents) final project.

An LLM agent tunes a model by itself: it picks the settings, trains, reads the result, and tries
again. After every training run it writes short notes about what it learned into a **playbook**,
and it reads this playbook before every later run. We test whether these notes help on tasks the
agent has never seen.

![The agent loop](results/figures/agent_loop.png)

- **Study:** the agent practices on one task (24 rollouts of 3 training runs) and edits its
  playbook, which holds at most 10 notes of 40 words.
- **Exam:** the playbook is frozen and the agent gets one training run, with no feedback, on a
  new task. The baseline is the same agent with an empty playbook.

## Result

After the study, the first training run on a new task is better on all five exam tasks.

| Exam task | Model | Studies | Before the study | After the study | Gain |
|---|---|---:|---:|---:|---:|
| Letter | MLP | 13 | 90.2 | 95.1 | +4.9 |
| Chess | MLP | 13 | 57.6 | 61.7 | +4.1 |
| CIFAR-100 | CNN | 7 | 48.1 | 55.5 | +7.4 |
| QNLI | Transformer (LoRA) | 11 | 77.7 | 82.3 | +4.6 |
| SST-2 | Transformer (LoRA) | 11 | 76.8 | 78.1 | +1.3 |

Exam accuracy (%), mean over independent studies.

![Exam accuracy before and after the study](results/figures/before_after.png)

We also find that:

- one run with the playbook beats three runs without it on four of the five tasks;
- a longer study gives a better exam;
- a single note carries most of the gain, and we can name it;
- notes that keep measured numbers help, while general advice does not.

## Run it

You need Linux with one NVIDIA GPU, Python 3.12 or newer, and an
[OpenRouter](https://openrouter.ai) API key (the agent calls `openai/gpt-6-luna`).

### 1. Setup

```bash
git clone https://github.com/weiweiwu007/cs329z-ml-agent.git
cd cs329z-ml-agent
python3 -m venv .venv
.venv/bin/pip install -c requirements-lock.txt -e '.[all,dev]'
```

Put your key in a file outside the repository, for example `~/openrouter.env`:

```
OPENROUTER_API_KEY=your-key-here
```

Optional: `.venv/bin/python -m pytest -q` runs the tests in about a minute. They train tiny
models and make no LLM calls.

### 2. Quick check (a few minutes, about 0.01 USD)

One practice rollout on the MLP practice task, then the exam on Letter before and after. This
checks that everything works; one rollout is too little practice to expect a gain.

```bash
export DATA=$PWD/data OUT=$PWD/out KEY=~/openrouter.env
export RSI_OPTS=explore=1          # the prompt options of the reported agent
export CUDA_VISIBLE_DEVICES=0      # exactly one GPU must be visible
RSI=".venv/bin/python -m rsi_ml.rsi.cli"

# Download and split the data (once).
$RSI data --data $DATA --tasks covertype15k-e5,letter-e5

# Study: practice and write the playbook.
$RSI study --data $DATA --out $OUT --task covertype15k-e5 --label mlp \
    --rollouts 1 --runs 3 --practice-seed 1 --env-file $KEY

# Exam before the study (empty playbook) and after it (the playbook just written).
$RSI exam --data $DATA --out $OUT --task letter-e5 --arm barebone --seeds 1 --env-file $KEY
$RSI exam --data $DATA --out $OUT --task letter-e5 --arm mlp \
    --playbook $OUT/study/mlp/playbook.json --seeds 1 --env-file $KEY

# Remove one note at a time and rerun the exam.
$RSI ablate --data $DATA --out $OUT --task letter-e5 --label mlp \
    --playbook $OUT/study/mlp/playbook.json --seeds 1 --env-file $KEY

# Tables and figures.
$RSI figures --out $OUT
```

Then look at:

| File | Content |
|---|---|
| `out/study/mlp/playbook.md` | The notes the agent wrote, and every edit with its reason |
| `out/study/mlp/rollout-1/` | Every proposal, check, training result and analysis |
| `out/reports/EXAM.md` | Exam score before and after the study |
| `out/reports/ABLATION.md` | Exam score with one note removed |
| `out/api-ledger.jsonl` | Cost of every LLM call |

Every command can be stopped and started again: a finished step is read back, never repeated.

### 3. The full study

Use the same commands with `--rollouts 24` and `--seeds 1,2,3`, in a new output folder.

| Model | `--label` | Practice task | Exam tasks |
|---|---|---|---|
| MLP | `mlp` | `covertype15k-e5` | `letter-e5`, `chess-e5` |
| CNN | `cnn` | `cifar10-e5` | `cifar100-e5` |
| Transformer (frozen BERT-Tiny with LoRA) | `lora` | `mnli100k-lora-75s` | `qnli-lora-75s`, `sst2-lora-75s` |

One study costs about 0.5 USD and needs about 3 GB of disk. On our server (one RTX A6000 per
training run) it took about 1 hour for the MLP, 2 hours for the CNN and up to 5 hours for the
Transformer. The limit per training run is in seconds, so scores on a slower GPU will be lower.
One study gives one playbook, and studies differ from each other; the table above averages 7 to
13 studies.

### 4. The other experiments

| Experiment | How |
|---|---|
| Baseline with three runs and feedback | `exam --arm barebone-3runs --runs 3`, without `--playbook` |
| Exam after K practice rollouts | `python scripts/lab/curve_snap.py $OUT mlp 1 2 4 8`, then `exam --arm mlp-after-08 --playbook $OUT/study/mlp/snapshots/after-08.json` |
| Exam with a single note | `python scripts/lab/only_snap.py $OUT mlp`, then `exam --arm mlp-only-b2 --playbook $OUT/study/mlp/snapshots/only-b2.json` |
| Notes as general advice only | study and exams with `RSI_OPTS=explore=1,general=1` |
| General notes, numbers allowed | study and exams with `RSI_OPTS=explore=1,general=lite` |

## Results without a GPU

[`results/`](results/) holds the tables behind every number in the report, the playbook of every
study (49) as the agent wrote it, and the figures. To redraw the figures and recompute the numbers:

```bash
pip install matplotlib
python scripts/make_report_figures.py
```

## Repository layout

| Path | Content |
|---|---|
| `src/rsi_ml/rsi/` | The agent: `prompts.py` (the fixed instructions), `session.py` (one rollout), `checker.py`, `study.py` (study, exam, ablation), `tasks.py`, `datasets.py`, `cli.py` |
| `src/rsi_ml/tasks/` | The fixed training programs: `mlp.py`, `cnn.py`, `lora.py` |
| `tests/` | Tests of the trainers (tiny models) and of the loop, checker and playbook (scripted LLM) |
| `results/` | Result tables, figures and all 49 playbooks of the report |
| `scripts/make_report_figures.py` | Draws the report's figures from `results/tables/` |
| `scripts/lab/` | Every script used to run, monitor, check and analyze the reported studies on a shared GPU server. Their paths are fixed to that server; they are kept as a record |
| `legacy/` | Earlier versions of the project (hand-designed workflows), not used by the final agent |

The agent cannot write or run code: it only fills in the settings of the fixed training programs,
and code checks every LLM reply before anything runs. All scores are accuracy on validation rows,
computed by code.
