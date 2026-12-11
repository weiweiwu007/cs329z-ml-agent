"""CPU-only report fixtures. Invented fixture values are not experiment results.

No ML/training/API imports, no remote actions, and no report files are produced.
Run: python scripts/research_report_checks_20261119.py
"""

import hashlib
import json
import tempfile
from copy import deepcopy
from pathlib import Path

import research_study_report_20261119 as report


def fixture():
    # Same below-baseline branch pattern as the workflow's software fixture.
    records = [
        {
            "trial_id": f"trial-{i:04d}",
            "index": i,
            "recipe": {"hidden_sizes": [64 + i * 16]},
            "plan": {},
            "result": {
                "status": "completed",
                "metrics": {"accuracy": score},
                "compute_seconds": 1.0,
                "parameter_count": 100 + i,
            },
        }
        for i, score in enumerate((0.8, 0.6, 0.55, 0.65))
    ]
    metadata = {
        "trial-0000": {"parent_trial_id": None, "branch_id": None, "branch_creation": False},
        "trial-0001": {
            "parent_trial_id": "trial-0000",
            "branch_id": "branch-1",
            "branch_creation": True,
        },
        "trial-0002": {
            "parent_trial_id": "trial-0000",
            "branch_id": "branch-2",
            "branch_creation": True,
        },
        "trial-0003": {
            "parent_trial_id": "trial-0002",
            "branch_id": "branch-2",
            "branch_creation": False,
        },
    }
    branches = {
        "branch-1": {"best_trial_id": "trial-0001"},
        "branch-2": {"best_trial_id": "trial-0003"},
    }
    usage = {"calls": 4, "cost_usd": 0.01}
    state = {
        "design_version": report.DESIGN_VERSION,
        "next_node": "done",
        "stop_reason": "trial_budget_exhausted",
        "experiments": records,
        "diagnostic_seconds": 0.0,
        "usage": usage,
        "branches": branches,
        "lessons": [],
    }
    summary = {
        "task_id": "fixture",
        "seed": 1,
        "metric": "accuracy",
        "stop_reason": "trial_budget_exhausted",
        "trial_ids": [r["trial_id"] for r in records],
        "total_trials": 4,
        "best_score": 0.8,
        "diagnostic_seconds": 0.0,
        "total_compute_seconds": 4.0,
        "usage": usage,
    }
    receipt = {
        "design_version": report.DESIGN_VERSION,
        "summary_sha256": "fixture-sha256",
        "branch_count": 2,
        "lessons": 0,
    }
    job = {
        "state": "completed",
        "exit_code": 0,
        "summary_sha256": "fixture-sha256",
        "phase_receipt_verified": True,
        "phase_consistency_issues": [],
    }
    run = report.ResearchRun(
        "SOFTWARE-FIXTURE-NOT-RESULTS",
        "fixture",
        1,
        "B",
        "accuracy",
        "software fixture",
        status="completed",
        total_budget=10.0,
    )
    run.records, run.trial_metadata, run.branches = records, metadata, branches
    report.account_records(run, [], report.common.Inputs())
    return run, state, summary, receipt, job


def phase_fixtures():
    """Phase files are software fixtures in a temporary directory, never run results."""
    with tempfile.TemporaryDirectory(prefix="research-report-phase-fixture-") as directory:
        root = Path(directory)
        protocol = {"design_version": report.DESIGN_VERSION, "fixture_only": True}
        protocol_bytes = json.dumps(protocol).encode()
        (root / "protocol.json").write_bytes(protocol_bytes)
        protocol_sha = hashlib.sha256(protocol_bytes).hexdigest()
        spec = {
            "study_id": "PHASE-SCHEMA-FIXTURE-NOT-RESULTS",
            "tasks": {"fixture": {"seeds": [1, 2]}},
            "arms": ["A", "B"],
        }
        a, b, c, d = (
            "fixture.seed-1.A",
            "fixture.seed-1.B",
            "fixture.seed-2.A",
            "fixture.seed-2.B",
        )

        def write_phase(number, jobs, phase_status):
            path = root / "provenance" / "phases" / f"phase-{number}" / "execution.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "design_version": report.DESIGN_VERSION,
                "started": f"2026-11-19T0{number}:00:00+00:00",
                "protocol_sha256": protocol_sha,
                "jobs": list(jobs),
                "job_status": jobs,
                "status": phase_status,
            }
            path.write_text(json.dumps(payload))
            return path

        first = write_phase(
            1,
            {
                a: {
                    "status": "completed",
                    "exit_code": 0,
                    "seconds": 10.0,
                    "summary_sha256": "a-hash",
                },
                b: {"status": "failed", "exit_code": 1, "seconds": 2.0},
            },
            "incomplete",
        )
        second = write_phase(
            2,
            {
                b: {"status": "running", "started": "2026-11-19T02:00:01+00:00"},
                c: {
                    "status": "completed",
                    "exit_code": 0,
                    "seconds": 3.0,
                    "summary_sha256": "c-hash",
                },
            },
            "running",
        )
        inputs = report.common.Inputs()
        scheduler = report.read_phase_scheduler(root, spec, inputs)
        assert scheduler["jobs"][a]["state"] == "completed"
        assert scheduler["jobs"][a]["seconds"] == 10.0
        assert scheduler["jobs"][b]["state"] == "running"
        assert scheduler["jobs"][b]["seconds"] is None
        assert scheduler["jobs"][b]["recorded_wall_seconds"] == 2.0
        second = write_phase(
            2,
            {
                b: {
                    "status": "completed",
                    "exit_code": 0,
                    "seconds": 5.0,
                    "summary_sha256": "b-hash",
                },
                c: {
                    "status": "completed",
                    "exit_code": 0,
                    "seconds": 3.0,
                    "summary_sha256": "c-hash",
                },
            },
            "completed",
        )
        third = write_phase(
            3,
            {
                a: {"status": "already_done", "summary_sha256": "a-hash"},
                b: {"status": "already_done", "summary_sha256": "b-hash"},
                d: {"status": "already_done", "summary_sha256": "d-hash"},
            },
            "completed",
        )
        inputs = report.common.Inputs()
        scheduler = report.read_phase_scheduler(root, spec, inputs)
        assert scheduler["jobs"][a]["state"] == "done_before"
        assert scheduler["jobs"][a]["seconds"] == 10.0
        assert scheduler["jobs"][b]["seconds"] == 7.0
        assert scheduler["jobs"][b]["execution_phase_count"] == 2
        assert scheduler["jobs"][c]["state"] == "completed"  # Later phases did not contain it.
        assert (
            scheduler["jobs"][d]["seconds"] is None
        )  # A skip receipt supplies no training runtime.
        assert all(str(path.resolve()) in inputs.hashes for path in (first, second, third))
        mirror_path = root / "status" / "agents.json"
        mirror_path.parent.mkdir()
        mirror = {
            "design_version": report.DESIGN_VERSION,
            "jobs": {
                a: {
                    "state": "done_before",
                    "exit_code": 0,
                    "summary_sha256": "a-hash",
                    "phase": "/remote/phase-3",
                }
            },
        }
        mirror_path.write_text(json.dumps(mirror))
        assert report.read_phase_scheduler(root, spec, report.common.Inputs())["jobs"][a][
            "phase_receipt_verified"
        ]
        mirror["jobs"][a]["state"] = "running"
        mirror_path.write_text(json.dumps(mirror))
        assert not report.read_phase_scheduler(root, spec, report.common.Inputs())["jobs"][a][
            "phase_receipt_verified"
        ]
        mirror["jobs"][a] = {
            "state": "completed",
            "exit_code": 0,
            "summary_sha256": "a-hash",
            "phase": "/remote/phase-1",
        }
        mirror_path.write_text(json.dumps(mirror))
        assert report.read_phase_scheduler(root, spec, report.common.Inputs())["jobs"][a][
            "phase_receipt_verified"
        ]  # Known older mirror cannot erase a newer receipt.
        mirror["jobs"][a]["phase"] = "/remote/uncopied-phase-9"
        mirror_path.write_text(json.dumps(mirror))
        assert not report.read_phase_scheduler(root, spec, report.common.Inputs())["jobs"][a][
            "phase_receipt_verified"
        ]
        # A newer failed phase must replace an earlier successful status, never carry it forward.
        mirror_path.write_text(json.dumps({"design_version": report.DESIGN_VERSION, "jobs": {}}))
        write_phase(4, {a: {"status": "failed", "exit_code": 1, "seconds": 1.0}}, "incomplete")
        latest = report.read_phase_scheduler(root, spec, report.common.Inputs())["jobs"][a]
        assert latest["state"] == "failed" and latest["seconds"] == 11.0


def main():
    phase_fixtures()
    run, state, summary, receipt, job = fixture()
    check = lambda r, s, sm, rc, j: report.completion_issues(
        r, s, sm, rc, j, {"stop_on_target": False}, "fixture-sha256"
    )
    assert check(run, state, summary, receipt, job) == []
    assert run.horizon == 3.0  # A "completed" string alone cannot extend a curve.
    run.completion_verified = True
    assert run.horizon == 9.0
    assert run.score_at(9.0) == 0.8
    # The branch incumbent can improve while both branches remain below the shared baseline.
    assert run.points[-1]["best_score"] == 0.8
    last = run.decisions[-1]
    assert last["parent_trial_id"] == "trial-0002" and last["parent_score"] == 0.55
    assert abs(last["gain_over_parent_pp"] - 10.0) < 1e-9
    assert abs(last["gain_over_best_pp"] + 15.0) < 1e-9
    assert last["parent_was_nonleading"] and not last["new_best_from_nonleading_existing_branch"]
    assert last["outcome"] == "regression" and not last["branch_creation"]
    copied_run = deepcopy(run)
    copied_run.arm = "B"
    individual = report.individual_candidate_rows({"runs": [run, copied_run]})
    assert sum(row["arm"] == "baseline" for row in individual) == 1
    assert len(individual) == 2 * len(run.records) - 1
    assert all(row["individual_compute_seconds"] == 1.0 for row in individual)
    # Zero-effect contrasts stay zero; the helper does not select a winner.
    tied = []
    for arm in "ABCD":
        member = deepcopy(run)
        member.arm = arm
        tied.append(member)
    contrasts = report.factor_contrasts(
        {"id": "SOFTWARE-FIXTURE-NOT-RESULTS", "tasks": ["fixture"], "runs": tied}
    )
    assert len(contrasts) == 5 and all(c["difference_pp"] == 0.0 for c in contrasts)
    cases = []
    broken = deepcopy(state)
    broken["next_node"] = "proposal"
    cases.append((broken, summary, receipt, job))
    broken = deepcopy(state)
    broken["experiments"] = broken["experiments"][:-1]
    cases.append((broken, summary, receipt, job))
    broken = deepcopy(summary)
    broken["best_score"] = 0.9
    cases.append((state, broken, receipt, job))
    broken = deepcopy(summary)
    broken["total_compute_seconds"] = 5.0
    cases.append((state, broken, receipt, job))
    broken = deepcopy(summary)
    broken["usage"] = {"calls": 5}
    cases.append((state, broken, receipt, job))
    broken = deepcopy(receipt)
    broken["summary_sha256"] = "wrong"
    cases.append((state, summary, broken, job))
    cases.append((state, summary, {}, job))
    cases.append((state, summary, receipt, {"state": "failed", "exit_code": 1}))
    cases.append((state, summary, receipt, {"state": "running"}))
    broken_state, broken_summary = deepcopy(state), deepcopy(summary)
    broken_state["stop_reason"] = broken_summary["stop_reason"] = "provider_unavailable"
    cases.append((broken_state, broken_summary, receipt, job))
    for s, sm, rc, j in cases:
        current = deepcopy(run)
        current.completion_issues = check(current, s, sm, rc, j)
        assert current.completion_issues
        current.completion_verified = not current.completion_issues
        current.status = "completed" if current.completion_verified else "inconsistent snapshot"
        assert current.horizon == 3.0 and current.score_at(4.0) is None
    print(
        "CPU-only report fixtures passed: phase history/latest status and cumulative wall-time preservation; already_done/mirror conflicts; coherent terminal receipts; ten crash/mixed-copy cases censored; shared global baseline; all individual candidates with deduplicated baseline; zero-effect contrasts. No experiment results produced."
    )


if __name__ == "__main__":
    main()
