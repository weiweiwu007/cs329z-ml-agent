"""Exercise report accounting and rendering on fabricated data confined to a temp directory."""

import csv
import json
import tempfile
from pathlib import Path

from v3_report import ARMS, VERSION, fingerprint, report


def check():
    with tempfile.TemporaryDirectory(prefix="synthetic-v3-report-") as temp:
        root = Path(temp)
        study, out = root / "fixture", root / "report"
        protocol = {
            "study_id": "SYNTHETIC",
            "tasks": {"covertype": {}, "cifar100": {}, "sst2": {}},
            "seeds": [1, 2],
        }
        study.mkdir()
        (study / "protocol.json").write_text(json.dumps(protocol))
        for seed in protocol["seeds"]:
            for arm in ARMS:
                folder = study / "runs" / "covertype" / f"seed-{seed}" / arm
                folder.mkdir(parents=True)
                segments = []
                score = 0.7 + seed / 100
                stages = (
                    [
                        ("baseline", 0, 0.6, "completed", "baseline"),
                        ("screen", 2, 0.99, "screened", "discarded"),
                        ("screen", 1, 0.77, "screened", "ok"),
                        ("promotion", 2, score, "completed", "ok"),
                        ("promotion" if arm in ("C", "D") else "full", 2, None, "failed", "failed"),
                        (
                            "promotion" if arm in ("C", "D") else "full",
                            2,
                            0.97,
                            "completed",
                            "late",
                        ),
                    ]
                    if arm in ("C", "D")
                    else [
                        ("baseline", 0, 0.6, "completed", "baseline"),
                        ("full", 5, score, "completed", "ok"),
                        ("promotion" if arm in ("C", "D") else "full", 2, None, "failed", "failed"),
                        (
                            "promotion" if arm in ("C", "D") else "full",
                            2,
                            0.97,
                            "completed",
                            "late",
                        ),
                    ]
                )
                for stage, charge, value, status, candidate_id in stages:
                    segments.append(
                        {
                            "round": int(stage != "baseline"),
                            "candidate_id": candidate_id,
                            "stage": stage,
                            "charged_seconds": charge,
                            "cumulative_seconds": sum(i["charged_seconds"] for i in segments)
                            + charge,
                            "full_score_eligible": stage != "screen" and status == "completed",
                            "status": status,
                            "score": value,
                        }
                    )
                data = {
                    "study_id": "SYNTHETIC",
                    "design_version": VERSION,
                    "protocol_hash": fingerprint(protocol),
                    "task": "covertype",
                    "seed": seed,
                    "arm": arm,
                    "metric": "accuracy",
                    "completed": True,
                    "stop_reason": "budget_exhausted",
                    "baseline_score": 0.6,
                    "budget_seconds": 8,
                    "segments": segments,
                }
                for task in protocol["tasks"]:
                    destination = study / "runs" / task / f"seed-{seed}" / arm / "summary.json"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_text(json.dumps({**data, "task": task}))
        report(study, out)
        with (out / "runs.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 24
        for row in rows:
            assert float(row["best_within_budget"]) == 0.7 + int(row["seed"]) / 100
            assert int(row["completed_candidates_in_budget"]) == 1
            assert float(row["spent_seconds"]) == 9
        assert (out / "covertype.png").read_bytes().startswith(b"\x89PNG")
        assert (out / "covertype.pdf").read_bytes().startswith(b"%PDF-")
        assert (out / "covertype-seeds.png").is_file()
        assert (out / "index.html").is_file()
        assert (out / "all-tasks.png").read_bytes().startswith(b"\x89PNG")
        assert (out / "all-tasks.pdf").read_bytes().startswith(b"%PDF-")
        try:
            report(study, out, "sst2")
        except ValueError as e:
            assert "different report" in str(e)
        else:
            raise AssertionError("A scoped report could overwrite the study report")
        # A missing seed must never silently change the replication set.
        (folder / "summary.json").unlink()
        per_task = root / "sst2-report"
        report(study, per_task, "sst2")
        assert json.loads((per_task / "provenance.json").read_text())["report_scope"] == "task:sst2"
        assert not (per_task / "all-tasks.png").exists()
        try:
            report(study, out)
        except FileNotFoundError:
            return
        raise AssertionError("A missing arm/seed was accepted")


if __name__ == "__main__":
    check()
    print("Synthetic report check passed (plots and data removed with temp directory).")
