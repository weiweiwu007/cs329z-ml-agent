# Results

Everything here is small and needs no GPU. `python scripts/make_report_figures.py` redraws the
figures and rewrites `figures/stats.txt` from the tables.

## Tables

Scores are exam accuracy in percent. In the files, a note is called a "bullet" and the baseline
is called "barebone" or "Before".

| File | Content | In the report |
|---|---|---|
| `tables/all-recipe-studies-ranked.csv` | Every study and exam task: score before and after the study | Figure 3, Table 2 |
| `tables/catch-up.csv` | Baseline with three training runs and feedback, against the first run with a playbook | Figure 4 |
| `tables/curve-all.csv` | Exam with the playbook as it stood after 0 to 24 practice rollouts | Figure 5 |
| `tables/ablation.csv` | Exam with one note removed (`-b2` means without note 2) | Table 3 |
| `tables/single-bullet.csv` | Exam with a single note (`b2` means note 2 alone) | Table 3 |
| `tables/specificity.csv` | Exam under three rules for how notes may be written | Figure 6 |
| `tables/specificity-settings.csv` | The settings the agent chose under each rule | Section 5.5 |

Study names: the letter after the dash gives the model kind (`m` MLP, `c` CNN, `l` Transformer
with LoRA), for example `r10-mexpb`. Task names: `letter-e5` is Letter with at most 5 epochs,
`qnli-lora-75s` is QNLI with LoRA and at most 75 seconds.

## Playbooks

`playbooks/` holds the playbook of every study in the tables, 49 in all: the notes exactly as the
agent wrote them, followed by every edit and its reason. The file name is the study name plus the
model kind.

| Studies | Rule for writing notes | Count |
|---|---|---:|
| `r7-*`, `r8-*`, `r10-*` | No restriction (the reported agent) | 31 |
| `r11-*` | General advice only | 9 |
| `r12-*` | General, numbers allowed | 9 |

`r10-mexpb-mlp.md` is the playbook quoted in the report (best Chess score). `r10-cexph-cnn.md` has
the best CIFAR-100 score and `r10-lexpf-lora.md` the best QNLI score.

## Figures

`figures/before_after.png`, `catch_up.png`, `learning_curve.png` and `specificity.png` are
Figures 3 to 6 of the report. `figures/agent_loop.png` is Figure 1. `figures/stats.txt` lists
every number quoted in the report.
