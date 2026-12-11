"""Calculate paired half-budget gains and first improvement times from a final audited study."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

SEEDS = (1, 2, 3)
ARMS = "ABCD"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(left, right, label):
    require(math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12), f"Mismatch in {label}")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return (row["task"], int(row["seed"]), row["arm"])


def per_seed(run, segments, audit, budget):
    task, seed, arm = key(run)
    baseline = float(run["baseline_score"])
    ceiling = float(run["budget_seconds"])
    require(math.isfinite(ceiling) and ceiling == budget > 0, f"{task}: incorrect time allowance")
    require(0 <= baseline <= 1, f"{task}: invalid baseline")
    same(baseline, audit["baseline_score"], "audited starting score")
    best, halfway, first = baseline, baseline, None
    previous, complete, validated = 0.0, 0, set()
    ordered = sorted(segments, key=lambda row: int(row["segment"]))
    require(ordered and [int(row["segment"]) for row in ordered] == list(range(len(ordered))),
            f"{task}/{seed}/{arm}: missing or repeated segment")
    for i, row in enumerate(ordered):
        charge, at = float(row["charged_seconds"]), float(row["cumulative_seconds"])
        require(math.isfinite(charge) and charge >= 0 and math.isfinite(at), "Invalid charge")
        same(at, previous + charge, "stage timing")
        previous = at
        stage, status = row["stage"], row["status"]
        require((stage == "baseline") == (i == 0), "Expected a shared baseline at time zero")
        require(row["within_budget"] == str(at <= ceiling), "Incorrect within-budget flag")
        if i == 0:
            require(at == 0 and status == "completed", "Invalid starting entry")
            same(float(row["score"]), baseline, "initial segment")
            eligible = True
        else:
            require(stage in (("full",) if arm in "AB" else ("screen", "promotion")), "Wrong stage for arm")
            successful = status == ("screened" if stage == "screen" else "completed")
            eligible = successful and stage != "screen" and at <= ceiling
            if successful:
                ref = row["candidate_id"] + "/" + stage
                require(ref in audit["scores"] and ref not in validated, "Stage missing from the raw-output audit")
                validated.add(ref)
                same(float(row["score"]), audit["scores"][ref], "audited candidate score")
            if eligible:
                complete += 1
                score = float(row["score"])
                if first is None and score > baseline:
                    first = at
                best = max(best, score)
        require(row["full_score_eligible"] == str(eligible), "Incorrect full-model eligibility")
        same(float(row["best_within_budget"]), best, "saved running best")
        # A score arriving exactly at the cutoff is available at that cutoff.
        if at <= ceiling / 2:
            halfway = best
    require(validated == set(audit["scores"]), "Some audited stages were missing from segments.csv")
    require(complete == int(run["completed_candidates_in_budget"]), "Incorrect completed candidate count")
    same(previous, float(run["spent_seconds"]), "reported spend")
    same(previous, audit["charged_seconds"], "audited spend")
    same(best, audit["best_score_at_budget"], "audited final score")
    same(best, float(run["best_within_budget"]), "reported final score")
    full_gain = 100 * (best-baseline)
    same(full_gain, float(run["gain_pp"]), "reported final gain")
    return {"task": task, "seed": seed, "arm": arm, "metric": run["metric"],
            "baseline": baseline, "half_budget_seconds": ceiling/2, "half_budget_score": halfway,
            "half_budget_gain_pp": 100*(halfway-baseline), "full_budget_seconds": ceiling,
            "full_budget_score": best, "full_budget_gain_pp": full_gain,
            "first_strict_gain_seconds": first, "reached_first_strict_gain": first is not None}


def write_appendix(root, report, audit, task_names):
    source = json.loads((root/"study-records/protocol.json").read_text())
    raw = json.dumps(source, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    require(hashlib.sha256(raw).hexdigest() == audit["protocol_hash"], "Frozen training budgets differ")
    runs = read_rows(report/"runs.csv")
    segments = defaultdict(list)
    for row in read_rows(report/"segments.csv"):
        segments[key(row)].append(row)
    expected = {(task,seed,arm) for task in task_names for seed in SEEDS for arm in ARMS}
    require(len(runs) == len(expected) and {key(row) for row in runs} == set(segments) == expected,
            "The matched-time appendix requires all 36 unique endpoints")
    details = {}
    for row in runs:
        task, seed, arm = key(row)
        details[task,seed,arm] = per_seed(row, segments[task,seed,arm],
                                         audit["checks"][f"{task}/seed-{seed}/{arm}"],
                                         source["tasks"][task]["budget_seconds"])
    body = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>Model gains at equal training time</title><style>body{font:16px/1.5 system-ui,sans-serif;color:#26373e;max-width:980px;margin:32px auto;padding:0 20px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:.4em .65em;border-bottom:1px solid #d7dfe3;text-align:right}th:first-child{text-align:left}thead th{font-size:.86em;vertical-align:bottom}h2{margin-top:1.7em}a{color:#005998}.scroll{overflow-x:auto}</style><main>',
            '<a href="index.html">← Combined report</a><h1>Model gains at equal training time</h1>',
            '<p>Each gain is the mean change in validation accuracy from each seed’s own starting model, in percentage points. All three seeds count equally. Both cutoffs use cumulative GPU time charged to training.</p>',
            '<p>A score becomes available when a full model finishes, including a promoted model that finishes after screening. A model finishing exactly at the cutoff counts. Between completions, the last best score carries forward. A seed that never beats its baseline by the full budget contributes zero gain.</p>']
    for task,label in task_names.items():
        sample=details[task,1,"A"]
        for seed in SEEDS:
            base=details[task,seed,"A"]["baseline"]
            require(all(details[task,seed,a]["metric"] == "accuracy" and
                        details[task,seed,a]["baseline"] == base for a in ARMS),
                    f"{task}: unequal starting scores or unexpected metric")
        half, full = sample["half_budget_seconds"]/60, sample["full_budget_seconds"]/60
        body.append(f'<h2>{escape(label)}</h2><div class="scroll"><table><thead><tr><th>Workflow</th><th>Mean gain at {half:g} min (pp)</th><th>Mean gain at {full:g} min (pp)</th><th>Seeds improved</th><th colspan="3" style="text-align:center">GPU minutes to first strict gain</th></tr><tr><th colspan="4"></th><th>Seed 1</th><th>Seed 2</th><th>Seed 3</th></tr></thead><tbody>')
        for arm in ARMS:
            rows=[details[task,s,arm] for s in SEEDS]
            hits=sum(r["reached_first_strict_gain"] for r in rows)
            cells=[arm, f'{mean(r["half_budget_gain_pp"] for r in rows):+.2f}',
                   f'{mean(r["full_budget_gain_pp"] for r in rows):+.2f}', f'{hits} / 3']
            cells += [f'{r["first_strict_gain_seconds"]/60:.2f}'
                      if r["first_strict_gain_seconds"] is not None else "Not reached" for r in rows]
            body.append(f'<tr><th scope="row">{cells[0]}</th>' + ''.join(f'<td>{c}</td>' for c in cells[1:]) + '</tr>')
        body.append('</tbody></table></div>')
    body.append('<p>“Not reached” means that the seed had no strict gain by its full task budget. First-gain times are shown separately for every seed. GPU times exclude planning calls and the original baseline training.</p><p><a href="fair-speed-seeds.csv">Per-seed values in seconds</a> · <a href="segments.csv">All charged training stages</a> · <a href="runs.csv">Final run endpoints</a></p></main></html>')
    ordered=[details[t,s,a] for t in task_names for a in ARMS for s in SEEDS]
    with TemporaryDirectory(dir=report) as tmp:
        temp=Path(tmp)
        with (temp/"fair-speed-seeds.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(ordered[0]))
            writer.writeheader()
            writer.writerows(ordered)
        (temp/"fair-speed.html").write_text("\n".join(body)+"\n")
        for name in ("fair-speed-seeds.csv","fair-speed.html"):
            (temp/name).replace(report/name)
